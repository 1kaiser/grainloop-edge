"""Supervisor for Colab GPU provisioning, smoke check, detached 10-fold CV, token refresh, and cleanup."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

COLAB_BIN = os.environ.get("COLAB_BIN") or shutil.which("colab") or "colab"
RCLONE_BIN = os.environ.get("RCLONE_BIN") or shutil.which("rclone") or "rclone"
PROJ_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJ_ROOT / "code"
OUT_ROOT = PROJ_ROOT / "output"
SESSION_NAME = "grainet-10fold-loop"


def run_cmd(cmd: list[str], timeout: int = 120, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


def refresh_colab_token(session_name: str) -> None:
    try:
        from colab_cli.common import State

        st = State()
        s = st.store.get(session_name)
        if not s:
            return
        for a in st.client.list_assignments():
            if a.endpoint == s.endpoint and a.runtime_proxy_info:
                st.store.add(
                    s.model_copy(
                        update={
                            "token": a.runtime_proxy_info.token,
                            "url": a.runtime_proxy_info.url,
                        }
                    )
                )
                print("[Supervisor] Refreshed Colab runtimeProxyInfo token.", flush=True)
                break
    except Exception as exc:
        print(f"[Supervisor] Token refresh note: {exc}", flush=True)


def cleanup_colab(session_name: str) -> None:
    print("[Supervisor] Stopping and unassigning Colab session...", flush=True)
    try:
        refresh_colab_token(session_name)
        subprocess.run([COLAB_BIN, "stop", "-s", session_name], timeout=60, check=False)
    except Exception as exc:
        print(f"[Supervisor] colab stop note: {exc}", flush=True)
    try:
        from colab_cli.common import State

        st = State()
        for rem in st.client.list_assignments():
            st.client.unassign(rem.endpoint)
    except Exception as exc:
        print(f"[Supervisor] unassign note: {exc}", flush=True)


def provision_gpu(session_name: str) -> str:
    candidates = [
        (["--gpu", "A100"], "A100", 35),
        (["--gpu", "L4"], "L4", 35),
        (["--gpu", "T4", "--high-mem"], "T4-highmem", 60),
        (["--gpu", "T4"], "T4", 90),
    ]
    for flags, label, wait_sec in candidates:
        print(f"[Supervisor] Trying colab new {flags} -s {session_name} (timeout={wait_sec}s) ...", flush=True)
        try:
            res = run_cmd([COLAB_BIN, "new", *flags, "-s", session_name], timeout=wait_sec, check=False)
            if res.returncode == 0:
                print(f"[Supervisor] Provisioned {label}: {res.stdout.strip()}", flush=True)
                return label
            print(f"[Supervisor] {label} unavailable (rc={res.returncode}): {res.stderr.strip()[:240]}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[Supervisor] {label} timed out after {wait_sec}s (likely 503 capacity retry); trying next tier...", flush=True)
            cleanup_colab(session_name)
    raise RuntimeError("No GPU accelerator available on Google Colab.")


def upload_with_retry(local_path: Path, remote_path: str, retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        res = run_cmd([COLAB_BIN, "upload", "-s", SESSION_NAME, str(local_path), remote_path], timeout=180, check=False)
        if res.returncode == 0:
            return
        print(f"[Supervisor] Upload attempt {attempt}/{retries} failed: {res.stderr.strip()[:200]}", flush=True)
        time.sleep(5)
    raise RuntimeError(f"Failed to upload {local_path}")


def exec_with_retry(
    script_path: Path,
    timeout: int = 120,
    wall_timeout: int | None = None,
    retries: int = 3,
    require_marker: str | None = None,
) -> subprocess.CompletedProcess:
    last_exc = None
    sub_timeout = wall_timeout if wall_timeout is not None else timeout + 60
    for attempt in range(1, retries + 1):
        try:
            res = run_cmd([COLAB_BIN, "exec", "-s", SESSION_NAME, "-f", str(script_path), "--timeout", str(timeout)], timeout=sub_timeout, check=False)
            has_tb = "Traceback (most recent call last):" in (res.stderr or "")
            marker_ok = require_marker is None or require_marker in (res.stdout or "")
            if res.returncode == 0 and not has_tb and marker_ok:
                return res
            print(
                f"[Supervisor] Exec attempt {attempt}/{retries} failed (rc={res.returncode}, tb={has_tb}, marker={marker_ok}):\n"
                f"STDOUT: {(res.stdout or '').strip()[-500:]}\nSTDERR: {(res.stderr or '').strip()[-800:]}",
                flush=True,
            )
        except Exception as exc:
            last_exc = exc
            print(f"[Supervisor] Exec attempt {attempt}/{retries} exception: {exc}", flush=True)
        time.sleep(5)
    raise RuntimeError(f"Failed to execute {script_path}: {last_exc}")


def download_with_retry(remote_path: str, local_path: Path, retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        res = run_cmd([COLAB_BIN, "download", "-s", SESSION_NAME, remote_path, str(local_path)], timeout=600, check=False)
        if res.returncode == 0 and local_path.exists() and local_path.stat().st_size > 1000:
            return
        print(f"[Supervisor] Download attempt {attempt}/{retries} failed: {res.stderr.strip()[:200]}", flush=True)
        time.sleep(10)
    raise RuntimeError(f"Failed to download {remote_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=85)
    parser.add_argument("--qat-epochs", type=int, default=18)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()

    # Package /content/code bundle cleanly
    bundle_src = Path("/tmp/grainet_code_bundle.tar.gz")
    with tarfile.open(bundle_src, "w:gz") as tar:
        for p in sorted(CODE_ROOT.rglob("*")):
            if "__pycache__" in p.parts or p.suffix in {".pyc", ".tar.gz"}:
                continue
            tar.add(p, arcname=str(Path("code") / p.relative_to(CODE_ROOT)))
    print(f"[Supervisor] Bundled code ({bundle_src.stat().st_size / 1e3:.1f} KB) -> {bundle_src}", flush=True)

    setup_py = Path("/tmp/colab_setup_and_smoke.py")
    setup_py.write_text(
        """import subprocess, sys, tarfile
with tarfile.open('/content/grainet_code_bundle.tar.gz', 'r:gz') as tf:
    tf.extractall('/content')
with open('/content/smoke.log', 'w') as fh:
    p = subprocess.Popen(
        [sys.executable, '-u', '/content/code/colab_pipeline/smoke_test_colab.py'],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in p.stdout:
        fh.write(line)
        fh.flush()
        print(line, end='', flush=True)
    rc = p.wait()
if rc != 0:
    raise RuntimeError(f'smoke_test_colab.py failed rc={rc}')
print('===SMOKE_PASS===', flush=True)
"""
    )

    launch_py = Path("/tmp/colab_launch_detached.py")
    launch_py.write_text(
        f"""import subprocess
from pathlib import Path
chk = subprocess.run(['pgrep', '-fa', 'run_10fold_cv_colab.py'], capture_output=True, text=True)
if chk.stdout.strip():
    print('ALREADY_RUNNING:' + chk.stdout.strip(), flush=True)
else:
    sh = Path('/content/run_grainet.sh')
    sh.write_text(
        "#!/bin/bash\\n"
        "python3 -u /content/code/colab_pipeline/run_10fold_cv_colab.py "
        "--epochs {args.epochs} --qat-epochs {args.qat_epochs} --folds {args.folds} --batch-size {args.batch_size} "
        "> /content/grainet_run.log 2>&1\\n"
    )
    subprocess.Popen(
        ['nohup', 'bash', str(sh)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        close_fds=True,
        start_new_session=True,
    )
print('===DETACHED_LAUNCHED===', flush=True)
"""
    )

    poll_py = Path("/tmp/colab_poll_keepalive.py")
    poll_py.write_text(
        """import json, subprocess
from pathlib import Path

st_file = Path('/content/grainet_status.json')
st = json.loads(st_file.read_text()) if st_file.exists() else {'state': 'starting'}
res_file = Path('/content/grainet_out/metrics/cv_results.jsonl')
lines = [l for l in res_file.read_text().splitlines() if l.strip()] if res_file.exists() else []
n_done = len(lines)
last_rec = json.loads(lines[-1]) if lines else {}
log_file = Path('/content/grainet_run.log')
tail = '\\n'.join(log_file.read_text().splitlines()[-8:]) if log_file.exists() else ''
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total', '--format=csv,noheader'], capture_output=True, text=True)
ps = subprocess.run(['pgrep', '-fa', 'run_10fold_cv_colab.py'], capture_output=True, text=True)
print('===POLL_STATUS===')
print(json.dumps({'status': st, 'folds_completed': n_done, 'last_rec': last_rec, 'proc_alive': bool(ps.stdout.strip()), 'gpu': gpu.stdout.strip()}))
print('===LOG_TAIL===')
print(tail)
"""
    )

    extract_py = Path("/tmp/colab_extract_only.py")
    extract_py.write_text(
        """import tarfile
with tarfile.open('/content/grainet_code_bundle.tar.gz', 'r:gz') as tf:
    tf.extractall('/content')
print('===EXTRACT_OK===', flush=True)
"""
    )

    try:
        gpu_label = provision_gpu(SESSION_NAME)
        upload_with_retry(bundle_src, "/content/grainet_code_bundle.tar.gz")
        if args.skip_smoke:
            print(f"[Supervisor] Extracting code bundle on {gpu_label} (--skip-smoke)...", flush=True)
            exec_with_retry(extract_py, timeout=60, retries=2, require_marker="===EXTRACT_OK===")
        else:
            print(f"[Supervisor] Running 7-model Colab GPU smoke check on {gpu_label}...", flush=True)
            smoke_res = exec_with_retry(setup_py, timeout=240, wall_timeout=900, retries=2, require_marker="===SMOKE_PASS===")
            print(smoke_res.stdout, flush=True)

            if args.smoke_only:
                print("[Supervisor] --smoke-only finished cleanly.", flush=True)
                return

        print("[Supervisor] Launching detached 10-fold CV + STE-QAT + LiteRT export...", flush=True)
        launch_res = exec_with_retry(launch_py, timeout=45, retries=3, require_marker="===DETACHED_LAUNCHED===")
        print(launch_res.stdout.strip(), flush=True)

        fold0_gate_checked = False
        consecutive_errs = 0
        last_refresh = time.time()
        while True:
            time.sleep(45)
            if time.time() - last_refresh > 1800:  # Refresh every 30 min (< 3600s JWT limit)
                refresh_colab_token(SESSION_NAME)
                last_refresh = time.time()

            try:
                poll = run_cmd(
                    [COLAB_BIN, "exec", "-s", SESSION_NAME, "-f", str(poll_py), "--timeout", "45"],
                    timeout=75,
                    check=False,
                )
                if poll.returncode != 0 or "===POLL_STATUS===" not in poll.stdout:
                    consecutive_errs += 1
                    print(f"[Supervisor] Poll warning ({consecutive_errs}/6): rc={poll.returncode} {poll.stderr.strip()[:160]}", flush=True)
                    if consecutive_errs >= 6:
                        raise RuntimeError("Exceeded consecutive poll retry budget.")
                    continue
                consecutive_errs = 0
                marker = poll.stdout.split("===POLL_STATUS===\n", 1)[1]
                json_line = marker.splitlines()[0]
                tail_txt = marker.split("===LOG_TAIL===\n", 1)[1] if "===LOG_TAIL===\n" in marker else ""
                info = json.loads(json_line)
                st = info["status"]
                lr = info.get("last_rec") or {}
                if not fold0_gate_checked and lr.get("model_key") == "loop_grain_vit" and lr.get("fold") == 0:
                    fold0_gate_checked = True
                    ent = lr.get("step_entropy_progression", [])
                    bstd = lr.get("cross_tile_bin_std", 0.0)
                    print(
                        f"[Supervisor] LoopGrainViT Fold-0 Gate: IoU={lr.get('iou', 0.0):.3f} | "
                        f"T4_IoU={lr.get('t4_iou', 0.0):.3f} | EMD={lr.get('emd', 0.0):.3f} | "
                        f"Direct_dm_MAE={lr.get('dm_direct_mae_cm', 0.0):.2f}cm | "
                        f"Fehr_dm_MAE={lr.get('dm_fehr_mae_cm', 0.0):.2f}cm | "
                        f"BinStd={bstd:.4f} | Entropy={[round(x, 4) for x in ent]}",
                        flush=True,
                    )
                    if bstd < 0.008:
                        raise RuntimeError(f"LoopGrainViT Fold-0 mode collapse detected: BinStd={bstd:.4f}")
                    if ent and ent[-1] >= ent[0]:
                        raise RuntimeError(f"LoopGrainViT Fold-0 entropy did not decrease across t=1..6: {ent}")
                print(
                    f"[Supervisor] state={st.get('state')} | arch={st.get('current_arch','-')} "
                    f"({st.get('arch_index','-')}/{st.get('total_arches','-')}) | "
                    f"folds_done={info['folds_completed']}/{args.folds * 7} | alive={info['proc_alive']} | gpu={info['gpu']}",
                    flush=True,
                )
                if tail_txt.strip():
                    print("  " + "\n  ".join(tail_txt.strip().splitlines()[-4:]), flush=True)

                if st.get("state") == "completed":
                    break
                if not info["proc_alive"] and st.get("state") != "completed":
                    raise RuntimeError(f"Detached runner exited prematurely! Tail:\n{tail_txt}")
            except subprocess.TimeoutExpired:
                consecutive_errs += 1
                print(f"[Supervisor] Poll TimeoutExpired ({consecutive_errs}/6).", flush=True)
                if consecutive_errs >= 6:
                    raise

        local_tar = OUT_ROOT / "grainet_10fold_bundle.tar.gz"
        print("[Supervisor] Downloading /content/grainet_10fold_bundle.tar.gz ...", flush=True)
        download_with_retry("/content/grainet_10fold_bundle.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_ROOT)
        print(f"[Supervisor] Unpacked outputs into {OUT_ROOT}", flush=True)

    finally:
        cleanup_colab(SESSION_NAME)


if __name__ == "__main__":
    main()
