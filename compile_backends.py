#!/usr/bin/env python3
"""
PyTorch Backend Compilation Analyzer

This script compiles PyTorch for different backends (CPU, CUDA, XPU, ROCm)
and identifies files that change content based on the backend.
"""

import os
import sys
import subprocess
import hashlib
import json
import shutil
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import pickle
import time
import platform


class BackendCompiler:
    def __init__(self, pytorch_root: str, output_dir: str, resume: bool = False):
        self.pytorch_root = Path(pytorch_root).absolute()
        self.output_dir = Path(output_dir).absolute()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Detect OS
        self.os_type = platform.system().lower()  # 'linux', 'darwin' (macOS), 'windows'
        self.is_windows = self.os_type == 'windows'
        self.is_macos = self.os_type == 'darwin'
        self.is_linux = self.os_type == 'linux'

        # Checkpoint file
        self.checkpoint_file = self.output_dir / "compilation_checkpoint.pkl"
        self.state_file = self.output_dir / "compilation_state.json"

        # Directories to track for changes
        self.track_dirs = [
            "build",
            "torch",
            "caffe2",
            "aten",
            "c10"
        ]

        # File extensions to track (OS-specific)
        if self.is_windows:
            self.track_extensions = {
                ".obj", ".lib", ".dll", ".pdb", ".exp",  # Windows object and library files
                ".h", ".hpp", ".cuh",  # Header files
                ".py", ".pyi",  # Python files
                ".cmake", ".txt"  # Build configuration files
            }
        elif self.is_macos:
            self.track_extensions = {
                ".o", ".dylib", ".a",  # macOS object and library files
                ".h", ".hpp", ".cuh",  # Header files
                ".py", ".pyi",  # Python files
                ".cmake", ".txt"  # Build configuration files
            }
        else:  # Linux
            self.track_extensions = {
                ".o", ".so", ".a",  # Linux object and library files
                ".h", ".hpp", ".cuh",  # Header files
                ".py", ".pyi",  # Python files
                ".cmake", ".txt"  # Build configuration files
            }

        self.results = {}
        self.backend_created_files = {}  # Track which files each backend creates
        self.completed_backends = set()
        self.failed_backends = set()

        # Load checkpoint if resuming
        if resume:
            self.load_checkpoint()

        # Convert sets to sets (in case they were loaded as lists from older versions)
        self.completed_backends = set(self.completed_backends)
        self.failed_backends = set(self.failed_backends)

    def save_checkpoint(self):
        """Save current state to checkpoint files."""
        # Save binary checkpoint with full results
        checkpoint_data = {
            'results': self.results,
            'backend_created_files': self.backend_created_files,
            'completed_backends': self.completed_backends,
            'failed_backends': self.failed_backends,
            'timestamp': datetime.now().isoformat(),
            'base_files': getattr(self, '_base_files', set())  # Save baseline
        }

        # Use atomic writes to prevent corruption
        checkpoint_temp = self.checkpoint_file.with_suffix('.tmp')
        state_temp = self.state_file.with_suffix('.tmp')

        try:
            with open(checkpoint_temp, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            checkpoint_temp.replace(self.checkpoint_file)
        except Exception as e:
            checkpoint_temp.unlink(missing_ok=True)
            raise Exception(f"Failed to save checkpoint: {e}")

        # Save human-readable state file
        state_data = {
            'timestamp': datetime.now().isoformat(),
            'completed_backends': list(self.completed_backends),
            'failed_backends': list(self.failed_backends),
            'pending_backends': [],  # Will be populated by caller
            'total_files_scanned': {backend: len(files) for backend, files in self.results.items()}
        }

        try:
            with open(state_temp, 'w') as f:
                json.dump(state_data, f, indent=2)
            state_temp.replace(self.state_file)
        except Exception as e:
            state_temp.unlink(missing_ok=True)
            raise Exception(f"Failed to save state file: {e}")

        print(f"Checkpoint saved to {self.checkpoint_file}")

    def load_checkpoint(self) -> bool:
        """Load state from checkpoint files."""
        if not self.checkpoint_file.exists():
            print(f"No checkpoint found at {self.checkpoint_file}")
            return False

        try:
            with open(self.checkpoint_file, 'rb') as f:
                checkpoint_data = pickle.load(f)

            self.results = checkpoint_data.get('results', {})
            self.backend_created_files = checkpoint_data.get('backend_created_files', {})
            self.completed_backends = checkpoint_data.get('completed_backends', set())
            self.failed_backends = checkpoint_data.get('failed_backends', set())

            # Restore baseline if available
            if 'base_files' in checkpoint_data:
                self._base_files = checkpoint_data['base_files']
                print(f"Restored baseline with {len(self._base_files)} files")

            timestamp = checkpoint_data.get('timestamp', 'unknown time')
            print(f"Checkpoint loaded from {timestamp}")
            print(f"Completed backends: {', '.join(sorted(self.completed_backends)) if self.completed_backends else 'None'}")
            print(f"Failed backends: {', '.join(sorted(self.failed_backends)) if self.failed_backends else 'None'}")

            return True
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            return False

    def run_command(self, cmd: List[str], cwd: str = None, env: Dict = None) -> Tuple[int, str, str]:
        """Execute a command and return exit code, stdout, and stderr."""
        if cwd is None:
            cwd = self.pytorch_root

        # Windows-specific: Handle shell requirement for certain commands
        use_shell = self.is_windows and any(c in str(cmd) for c in ['&&', '||', '|', '>', '<'])

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env if env else os.environ.copy(),
            text=True,
            shell=use_shell
        )
        stdout, stderr = process.communicate()
        return process.returncode, stdout, stderr

    def hash_file(self, filepath: Path) -> Optional[str]:
        """Calculate SHA256 hash of a file."""
        sha256_hash = hashlib.sha256()
        try:
            with open(filepath, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except (PermissionError, OSError) as e:
            print(f"Warning: Cannot hash {filepath}: {e}")
            return None

    def scan_files(self, backend: str) -> Dict[str, str]:
        """Scan relevant directories and hash files."""
        file_hashes = {}

        for track_dir in self.track_dirs:
            dir_path = self.pytorch_root / track_dir
            if not dir_path.exists():
                continue

            try:
                for file_path in dir_path.rglob("*"):
                    if file_path.is_file() and file_path.suffix in self.track_extensions:
                        relative_path = file_path.relative_to(self.pytorch_root)
                        # Convert to forward slashes for consistent storage
                        relative_path_str = str(relative_path).replace('\\', '/')
                        hash_value = self.hash_file(file_path)
                        if hash_value is not None:
                            file_hashes[relative_path_str] = hash_value
            except (PermissionError, OSError) as e:
                print(f"Warning: Cannot scan directory {dir_path}: {e}")

        return file_hashes

    def scan_files_existence(self) -> set:
        """Scan for file existence only (no hashing)."""
        existing_files = set()

        for track_dir in self.track_dirs:
            dir_path = self.pytorch_root / track_dir
            if not dir_path.exists():
                continue

            try:
                for file_path in dir_path.rglob("*"):
                    if file_path.is_file() and file_path.suffix in self.track_extensions:
                        relative_path = file_path.relative_to(self.pytorch_root)
                        relative_path_str = str(relative_path).replace('\\', '/')
                        existing_files.add(relative_path_str)
            except (PermissionError, OSError) as e:
                print(f"Warning: Cannot scan directory {dir_path}: {e}")

        return existing_files

    def clean_build(self):
        """Clean the build directory."""
        print("running make clean...")
        cmd = ["make", "clean"]
        returncode, _, stderr = self.run_command(cmd)
        if returncode != 0:
            print(f"Warning: make clean failed with return code {returncode}")
            print(stderr)
        else:
            print("Build directory cleaned successfully.")

        print("Cleaning build directory...")
        build_dir = self.pytorch_root / "build"
        if build_dir.exists():
            try:
                shutil.rmtree(build_dir)
            except (PermissionError, OSError) as e:
                print(f"Warning: Cannot fully clean build directory: {e}")
                # Try to continue anyway

        # Also clean CMake cache
        cmake_cache = self.pytorch_root / "CMakeCache.txt"
        if cmake_cache.exists():
            try:
                cmake_cache.unlink()
            except (PermissionError, OSError) as e:
                print(f"Warning: Cannot remove CMake cache: {e}")

    def setup_environment(self, backend: str) -> Dict[str, str]:
        """Set up environment variables for specific backend."""
        env = os.environ.copy()

        # Common settings
        env["CMAKE_BUILD_TYPE"] = "Release"
        env["BUILD_TEST"] = "0"  # Skip tests for faster compilation
        env["USE_CCACHE"] = "1"  # Use ccache if available
        env["MAX_JOBS"] = str(os.cpu_count() or 1)  # Use all available CPU cores

        # Windows-specific settings
        if self.is_windows:
            # Ensure proper Windows paths
            env["DISTUTILS_USE_SDK"] = "1"
            env["USE_NINJA"] = "1"  # Ninja is recommended on Windows

            # Find Visual Studio if not already set
            if "VCINSTALLDIR" not in env:
                # Try to find VS2019 or VS2022
                vs_paths = [
                    r"C:\Program Files\Microsoft Visual Studio\2022\Community",
                    r"C:\Program Files\Microsoft Visual Studio\2022\Professional",
                    r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise",
                    r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community",
                    r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Professional",
                    r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Enterprise",
                ]
                for vs_path in vs_paths:
                    if Path(vs_path).exists():
                        print(f"Found Visual Studio at: {vs_path}")
                        break

        if backend == "cpu":
            env["USE_CUDA"] = "0"
            env["USE_ROCM"] = "0"
            env["USE_XPU"] = "0"
            env["USE_MKLDNN"] = "1"

        elif backend == "cuda":
            env["USE_CUDA"] = "1"
            env["USE_ROCM"] = "0"
            env["USE_XPU"] = "0"
            # CUDA toolkit should be in PATH
            if self.is_windows and "CUDA_PATH" not in env:
                # Try common CUDA installation paths on Windows
                cuda_paths = [
                    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8",
                    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0",
                    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1",
                ]
                for cuda_path in cuda_paths:
                    if Path(cuda_path).exists():
                        env["CUDA_PATH"] = cuda_path
                        env["PATH"] = f"{cuda_path}\\bin;{env['PATH']}"
                        print(f"Found CUDA at: {cuda_path}")
                        break

        elif backend == "xpu":
            env["USE_CUDA"] = "0"
            env["USE_ROCM"] = "0"
            env["USE_XPU"] = "1"
            env["USE_MKLDNN"] = "1"

        elif backend == "rocm":
            env["USE_CUDA"] = "0"
            env["USE_ROCM"] = "1"
            env["USE_XPU"] = "0"
            # ROCm is typically Linux-only
            if self.is_windows:
                print("Warning: ROCm is not supported on Windows")

        return env

    def compile_backend(self, backend: str) -> bool:
        """Compile PyTorch for a specific backend."""
        # Check if already completed
        if backend in self.completed_backends:
            print(f"\n{backend.upper()} backend already compiled (from checkpoint)")
            return True

        # Check if previously failed (should be checked AFTER already completed check)
        if backend in self.failed_backends:
            print(f"\n{backend.upper()} backend previously failed")
            return False

        # Check OS compatibility
        if backend == "rocm" and self.is_windows:
            print(f"\nSkipping {backend.upper()} backend - not supported on Windows")
            self.failed_backends.add(backend)
            return False

        print(f"\n{'='*60}")
        print(f"Compiling PyTorch for {backend.upper()} backend")
        print(f"{'='*60}")

        start_time = time.time()

        # Clean previous build
        self.clean_build()

        # Set up environment
        env = self.setup_environment(backend)

        # Create build directory
        build_dir = self.pytorch_root / "build"
        build_dir.mkdir(exist_ok=True)

        # Run setup.py with proper escaping
        print(f"Running setup.py for {backend}...")

        returncode, stdout, stderr = self.run_command(["pip3", "install", "mkl-static", "mkl-include", "ninja", "cmake"], env=env)
        if returncode != 0:
            print(f"ERROR: Build failed for {backend} backend after {elapsed_time:.1f}s. Check {log_file}")
            self.failed_backends.add(backend)
            return False

        returncode, stdout, stderr = self.run_command(["pip3", "install", "-r", "requirements.txt"], env=env)
        if returncode != 0:
            print(f"ERROR: Build failed for {backend} backend after {elapsed_time:.1f}s. Check {log_file}")
            self.failed_backends.add(backend)
            return False

        if backend == "cuda":
            returncode, stdout, stderr = self.run_command([".ci/docker/common/install_magma.sh", "12.9"], env=env)
            if returncode != 0:
                print(f"ERROR: Build failed for {backend} backend after {elapsed_time:.1f}s. Check {log_file}")
                self.failed_backends.add(backend)
                return False

        # Windows vs Unix build commands
        if self.is_windows:
            # Windows often needs different build approach
            cmd = [sys.executable, "setup.py", "bdist_wheel", "--cmake"]
        else:
            cmd = [sys.executable, "setup.py", "bdist_wheel"]

        returncode, stdout, stderr = self.run_command(cmd, env=env)

        # Save build log with encoding handling for Windows
        log_file = self.output_dir / f"{backend}_build.log"
        try:
            with open(log_file, "w", encoding="utf-8", errors="replace") as f:
                f.write(f"=== STDOUT ===\n{stdout}\n\n=== STDERR ===\n{stderr}\n")
        except Exception as e:
            print(f"Warning: Failed to save build log: {e}")

        elapsed_time = time.time() - start_time

        if returncode != 0:
            print(f"ERROR: Build failed for {backend} backend after {elapsed_time:.1f}s. Check {log_file}")
            self.failed_backends.add(backend)
            return False

        print(f"Build completed for {backend} backend in {elapsed_time:.1f}s")
        return True

    def compare_backends(self):
        """Compare files across different backends."""
        print("\n\nAnalyzing file differences across backends...")

        all_files = set()
        for backend_files in self.results.values():
            all_files.update(backend_files.keys())

        # Files that exist in all backends but have different content
        content_differences = {}

        # Analyze which files are backend-specific
        # A file is backend-specific if it only appears in that backend's file list
        backend_specific_files = {backend: set() for backend in self.results}

        # First, collect all files from each backend
        all_backend_files = {}
        for backend in self.results:
            if backend in self.backend_created_files:
                all_backend_files[backend] = self.backend_created_files[backend]
            else:
                # Fallback to files with hashes
                all_backend_files[backend] = set(self.results[backend].keys())

        # Now find files unique to each backend
        for backend, files in all_backend_files.items():
            other_backends_files = set()
            for other_backend, other_files in all_backend_files.items():
                if other_backend != backend:
                    other_backends_files.update(other_files)

            # Files only in this backend
            backend_specific_files[backend] = files - other_backends_files

        # For content differences, check files that exist across backends
        for file_path in all_files:
            hashes = {}
            backends_with_file = []

            for backend, files in self.results.items():
                if file_path in files:
                    backends_with_file.append(backend)
                    hashes[backend] = files[file_path]

            # Only check content differences for files in multiple backends
            if len(backends_with_file) > 1:
                unique_hashes = set(hashes.values())
                if len(unique_hashes) > 1:
                    content_differences[file_path] = hashes

        # Store content differences for use in generate_all_changing_files_list
        self._content_differences = content_differences
        self._backend_specific_files = backend_specific_files

        # Save analysis results
        analysis = {
            "timestamp": datetime.now().isoformat(),
            "backends": list(self.results.keys()),
            "content_differences": content_differences,
            "backend_specific_files": {k: list(v) for k, v in backend_specific_files.items()},
            "summary": {
                "total_files_tracked": len(all_files),
                "files_with_content_differences": len(content_differences),
                "backend_specific_file_counts": {k: len(v) for k, v in backend_specific_files.items()}
            }
        }

        # Save detailed results
        results_file = self.output_dir / "backend_analysis.json"
        with open(results_file, "w") as f:
            json.dump(analysis, f, indent=2)

        # Generate human-readable report
        report_file = self.output_dir / "backend_analysis_report.txt"
        with open(report_file, "w") as f:
            f.write("PyTorch Backend Compilation Analysis Report\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Analysis Date: {analysis['timestamp']}\n")
            f.write(f"Backends Analyzed: {', '.join(analysis['backends'])}\n\n")

            f.write("SUMMARY\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total files tracked: {analysis['summary']['total_files_tracked']}\n")
            f.write(f"Files with content differences: {analysis['summary']['files_with_content_differences']}\n\n")

            f.write("Backend-specific file counts:\n")
            for backend, count in analysis['summary']['backend_specific_file_counts'].items():
                f.write(f"  {backend}: {count} files\n")

            f.write("\n\nFILES WITH CONTENT DIFFERENCES\n")
            f.write("-" * 30 + "\n")
            for file_path in sorted(content_differences.keys()):
                # Normalize path separators for display
                display_path = file_path.replace('\\', '/')
                f.write(f"\n{display_path}:\n")
                for backend, hash_val in content_differences[file_path].items():
                    f.write(f"  {backend}: {hash_val[:16]}...\n")

            f.write("\n\nBACKEND-SPECIFIC FILES\n")
            f.write("-" * 30 + "\n")
            for backend, files in backend_specific_files.items():
                if files:
                    f.write(f"\n{backend.upper()} only:\n")
                    for file_path in sorted(files)[:10]:  # Show first 10
                        # Normalize path separators for display
                        display_path = file_path.replace('\\', '/')
                        f.write(f"  - {display_path}\n")
                    if len(files) > 10:
                        f.write(f"  ... and {len(files) - 10} more files\n")

        print(f"\nAnalysis complete!")
        print(f"Results saved to: {results_file}")
        print(f"Report saved to: {report_file}")

        # Generate a single file with all changing files
        self.generate_all_changing_files_list(all_files)

        return analysis

    def generate_all_changing_files_list(self, all_files: set):
        """Generate a comprehensive list of backend-dependent files."""
        # Collect all truly backend-dependent files
        backend_dependent_files = set()

        # 1. Add all backend-specific files (exist only in specific backends)
        if hasattr(self, '_backend_specific_files'):
            for backend, files in self._backend_specific_files.items():
                backend_dependent_files.update(files)
        elif hasattr(self, 'backend_created_files'):
            # Fallback: if we haven't run compare_backends yet,
            # consider any file in any backend as potentially backend-dependent
            all_files_union = set()
            for backend, files in self.backend_created_files.items():
                all_files_union.update(files)
            backend_dependent_files.update(all_files_union)

        # 2. Add files with content differences across backends
        if hasattr(self, '_content_differences'):
            backend_dependent_files.update(self._content_differences.keys())

        # Save the comprehensive list
        changing_files_path = self.output_dir / "all_backend_dependent_files.txt"
        sorted_files = sorted(backend_dependent_files)

        with open(changing_files_path, "w") as f:
            f.write("# Backend-Dependent Files\n")
            f.write("# This includes:\n")
            f.write("#   - Files created only by specific backends\n")
            f.write("#   - Files with different content across backends\n\n")
            for file_path in sorted_files:
                f.write(f"{file_path}\n")

        print(f"\nBackend-dependent files list saved to: {changing_files_path}")
        print(f"Total backend-dependent files: {len(sorted_files)}")

        # Also save a detailed breakdown
        breakdown_path = self.output_dir / "backend_files_breakdown.txt"
        with open(breakdown_path, "w") as f:
            f.write("Backend-Specific Files Breakdown\n")
            f.write("=" * 40 + "\n\n")

            if hasattr(self, '_backend_specific_files'):
                for backend, files in self._backend_specific_files.items():
                    if files:  # Only show backends that have unique files
                        f.write(f"{backend.upper()} Backend-Specific Files: {len(files)}\n")
                        f.write("-" * 30 + "\n")
                        for file_path in sorted(files)[:20]:  # First 20 files
                            f.write(f"  {file_path}\n")
                        if len(files) > 20:
                            f.write(f"  ... and {len(files) - 20} more files\n")
                        f.write("\n")

            if hasattr(self, 'backend_created_files'):
                f.write("\nTotal files per backend:\n")
                f.write("-" * 30 + "\n")
                for backend, files in self.backend_created_files.items():
                    f.write(f"{backend}: {len(files)} files\n")
            else:
                f.write("No backend file data available\n")

        print(f"Detailed breakdown saved to: {breakdown_path}")

    def run(self, backends: List[str] = None):
        """Run the full compilation and analysis process."""
        if backends is None:
            backends = ["cpu", "cuda", "xpu", "rocm"]

        # Filter out already completed backends if resuming
        pending_backends = [b for b in backends if b not in self.completed_backends]

        # Also filter out failed backends unless explicitly requested again
        if self.failed_backends:
            retry_backends = [b for b in pending_backends if b in self.failed_backends]
            if retry_backends:
                print(f"\nNote: Retrying previously failed backends: {', '.join(retry_backends)}")

        if not pending_backends:
            print("\nAll requested backends already completed!")
        else:
            print(f"\nBackends to process: {', '.join(pending_backends)}")

            # Store pending backends for use in compile_backend
            self.pending_backends = pending_backends

        # Save initial checkpoint with pending backends info
        try:
            self.save_checkpoint()
        except Exception as e:
            print(f"Warning: Failed to save initial checkpoint: {e}")
            # Continue anyway - checkpoint is for recovery, not critical

        # Update state file with pending backends
        if self.state_file.exists():
            try:
                with open(self.state_file, 'r') as f:
                    state_data = json.load(f)
                state_data['pending_backends'] = pending_backends
                with open(self.state_file, 'w') as f:
                    json.dump(state_data, f, indent=2)
            except Exception as e:
                print(f"Warning: Failed to update state file: {e}")

        for backend in pending_backends:
            print(f"\nProcessing {backend} backend...")

            try:
                # Compile
                success = self.compile_backend(backend)

                if success:
                    # Scan all files created by this backend build
                    print(f"Scanning files for {backend} backend...")
                    backend_files = self.scan_files_existence()

                    # Store the complete set of files for this backend
                    self.backend_created_files[backend] = backend_files

                    # Now scan with hashes for all files
                    self.results[backend] = self.scan_files(backend)

                    # Save intermediate results
                    backend_file = self.output_dir / f"{backend}_files.json"
                    with open(backend_file, "w") as f:
                        json.dump(self.results[backend], f, indent=2)

                    # Save created files list
                    created_file = self.output_dir / f"{backend}_created_files.json"
                    with open(created_file, "w") as f:
                        json.dump(sorted(list(backend_files)), f, indent=2)

                    # Mark as completed
                    self.completed_backends.add(backend)
                    print(f"Successfully completed {backend} backend")
                    print(f"Files created by {backend}: {len(backend_files)}")
                else:
                    print(f"Skipping file scan for {backend} due to build failure")

                # Save checkpoint after each backend
                self.save_checkpoint()

            except KeyboardInterrupt:
                print("\n\nInterrupted! Saving checkpoint...")
                self.save_checkpoint()
                print("You can resume by running with --resume flag")
                raise
            except Exception as e:
                print(f"\nError processing {backend}: {e}")
                self.failed_backends.add(backend)
                self.save_checkpoint()
                continue

        # Compare results - but also generate file list even with single backend
        if len(self.results) >= 1:
            try:
                if len(self.results) > 1:
                    self.compare_backends()
                else:
                    print("\nOnly one backend completed - generating file list without comparison")
                    # Set empty backend-specific files for single backend case
                    self._backend_specific_files = {}
                    self._content_differences = {}

                # Generate the all files list
                all_files = set()
                for backend_files in self.results.values():
                    all_files.update(backend_files.keys())
                self.generate_all_changing_files_list(all_files)
            except Exception as e:
                print(f"\nError during analysis: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("\nNo successful builds to analyze")


def main():
    parser = argparse.ArgumentParser(description="Compile PyTorch for different backends and analyze differences")
    parser.add_argument("--pytorch-root", default=".", help="Path to PyTorch root directory")
    parser.add_argument("--output-dir", default="backend_analysis", help="Output directory for results")

    # OS-specific backend choices
    os_type = platform.system().lower()
    if os_type == 'windows':
        default_backends = ["cpu", "cuda"]  # ROCm not supported on Windows
        backend_choices = ["cpu", "cuda", "xpu"]
    else:
        default_backends = ["cpu", "cuda", "xpu", "rocm"]
        backend_choices = ["cpu", "cuda", "xpu", "rocm"]

    parser.add_argument("--backends", nargs="+", default=default_backends,
                       choices=backend_choices, help="Backends to compile")
    parser.add_argument("--resume", action="store_true", help="Resume from previous checkpoint")
    parser.add_argument("--status", action="store_true", help="Show current compilation status and exit")

    args = parser.parse_args()

    # Verify PyTorch root
    pytorch_root = Path(args.pytorch_root).absolute()
    if not (pytorch_root / "setup.py").exists():
        print(f"ERROR: {pytorch_root} does not appear to be a PyTorch root directory")
        print("Please run this script from the PyTorch root or specify --pytorch-root")
        sys.exit(1)

    # Check status
    if args.status:
        state_file = Path(args.output_dir) / "compilation_state.json"
        if state_file.exists():
            with open(state_file, 'r') as f:
                state = json.load(f)
            print("\nCompilation Status")
            print("=" * 40)
            print(f"Last checkpoint: {state['timestamp']}")
            print(f"Completed backends: {', '.join(state['completed_backends']) or 'None'}")
            print(f"Failed backends: {', '.join(state['failed_backends']) or 'None'}")
            print(f"Pending backends: {', '.join(state.get('pending_backends', [])) or 'None'}")
            print("\nFiles scanned per backend:")
            for backend, count in state['total_files_scanned'].items():
                print(f"  {backend}: {count} files")
        else:
            print("No compilation state found. Run without --status to start.")
        sys.exit(0)

    # Print system information
    print(f"Operating System: {platform.system()} {platform.release()}")
    print(f"Python Version: {sys.version.split()[0]}")
    print(f"PyTorch root: {pytorch_root}")
    print(f"Output directory: {args.output_dir}")
    print(f"Backends to compile: {', '.join(args.backends)}")
    if args.resume:
        print("Resuming from checkpoint...")

    # Create compiler instance and run
    compiler = BackendCompiler(str(pytorch_root), args.output_dir, resume=args.resume)
    compiler.run(args.backends)


if __name__ == "__main__":
    main()
