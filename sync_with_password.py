#!/usr/bin/env python3
"""
sync_with_password.py — Python-native SSH & SCP bundle sync for ReflectAI.
Uses paramiko to connect to the Raspberry Pi, uploads the update archive,
extracts it, and sets execution permissions on all scripts.
"""

import sys
import os
import tarfile
import paramiko
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

def create_bundle(bundle_path: Path):
    print("  [>] Scanning and packaging updated files into transfer bundle...")
    manifest_items = []
    
    # Exclude heavy models, .venv, .planning, git, etc.
    excludes = [
        ".planning", ".venv", ".git", ".gemini", ".vscode", "__pycache__",
        "models", "face_engine/models", "voice_engine/model", "logs",
        "voice_engine/espeak-ng-data"
    ]
    
    for root, dirs, files in os.walk(PROJECT_ROOT):
        # Filter directories in-place
        dirs[:] = [d for d in dirs if not any(d == ex or d.startswith(ex) for ex in excludes)]
        
        for file in files:
            full_path = Path(root) / file
            rel_path = full_path.relative_to(PROJECT_ROOT).as_posix()
            
            # Check exclusions
            if any(rel_path.startswith(ex) or f"/{ex}" in rel_path for ex in excludes):
                continue
            if rel_path.endswith((".tar.gz", ".zip", ".onnx", ".gguf", ".pyc", ".exe", ".dll")):
                continue
            if rel_path == "data/reflectai.db":
                continue
                
            manifest_items.append(rel_path)
            
    print(f"  [OK] Packaging {len(manifest_items)} files...")
    with tarfile.open(bundle_path, "w:gz") as tar:
        for rel in manifest_items:
            full = PROJECT_ROOT / rel
            if full.exists():
                tar.add(full, arcname=rel)
                
    size_kb = round(bundle_path.stat().st_size / 1024, 1)
    print(f"  [OK] Bundle created successfully ({size_kb} KB).")
    return len(manifest_items)

def sync_to_pi(host: str, username: str, password: str = None, remote_dir: str = "/home/reflectai/ReflectAI"):
    bundle_path = PROJECT_ROOT / "reflectai_update.tar.gz"
    try:
        create_bundle(bundle_path)
        
        print(f"  [>] Connecting to {username}@{host}:22 over SSH...")
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        
        # Connect using password or key
        ssh.connect(
            hostname=host,
            port=22,
            username=username,
            password=password,
            timeout=10.0,
            look_for_keys=True,
            allow_agent=True
        )
        print("  [OK] SSH connected successfully!")
        
        # Ensure remote dir exists
        ssh.exec_command(f"mkdir -p '{remote_dir}'")
        
        # Upload bundle via SFTP
        print("  [>] Uploading bundle via SFTP...")
        sftp = ssh.open_sftp()
        remote_bundle = f"/home/{username}/reflectai_update.tar.gz"
        sftp.put(str(bundle_path), remote_bundle)
        sftp.close()
        print("  [OK] Upload complete!")
        
        # Extract and set permissions
        print(f"  [>] Extracting files into {remote_dir}...")
        extract_cmd = f"tar -xzf {remote_bundle} -C '{remote_dir}' && rm -f {remote_bundle} && chmod +x '{remote_dir}'/*.sh '{remote_dir}'/systemd/*.sh 2>/dev/null || true"
        stdin, stdout, stderr = ssh.exec_command(extract_cmd)
        exit_code = stdout.channel.recv_exit_status()
        
        if exit_code == 0:
            print("  [OK] All files extracted and updated successfully!")
            
            # Authorize laptop's public key if available
            pubkey_path = Path.home() / ".ssh" / "id_ed25519.pub"
            if pubkey_path.exists():
                pubkey = pubkey_path.read_text().strip()
                auth_cmd = f"mkdir -p ~/.ssh && chmod 700 ~/.ssh && grep -qF '{pubkey}' ~/.ssh/authorized_keys 2>/dev/null || echo '{pubkey}' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
                ssh.exec_command(auth_cmd)
                print("  [OK] Authorized your laptop SSH key for future passwordless access!")
                
            print("\n  ============================================")
            print("         Sync Completed Successfully!         ")
            print("  ============================================")
            print(f"  Destination: {username}@{host}:{remote_dir}")
            print("\n  Next steps on Raspberry Pi:")
            print(f"    1. Connect:          ssh {username}@{host}")
            print(f"    2. Go to directory:  cd {remote_dir}")
            print("    3. Setup (1st time): ./setup_pi.sh")
            print("    4. Run everything:   ./start_reflectai.sh")
            print("       (Unified runner: Dashboard + Face ID + ESP32 + Voice + Kiosk)\n")
        else:
            err = stderr.read().decode().strip()
            print(f"  [X] Extraction failed (Exit code {exit_code}): {err}")
            
        ssh.close()
    finally:
        if bundle_path.exists():
            bundle_path.unlink()

if __name__ == "__main__":
    host = sys.argv[1] if len(sys.argv) > 1 else "10.250.185.9"
    user = sys.argv[2] if len(sys.argv) > 2 else "reflectai"
    pw = sys.argv[3] if len(sys.argv) > 3 else None
    
    if not pw:
        import getpass
        pw = getpass.getpass(f"Enter SSH password for {user}@{host}: ")
        
    sync_to_pi(host, user, pw)
