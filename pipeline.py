"""
Privacy-first FASTQ -> VCF pipeline (single-file, modular monolith style).

Stages:
 1) FastQC (quality control)
 2) BWA alignment (bwa mem) to GRCh38 reference
 3) SAM -> BAM conversion, sorting, indexing using samtools
 4) Variant calling using bcftools -> compressed VCF (.vcf.gz)

Design notes:
 - Uses subprocess without shell=True. Pipes are created with Popen where needed.
 - Validates files and required tool availability.
 - Configurable output directory and thread count.
 - All intermediate files stay on the local filesystem; no CSV conversion.
 - Clear function names, docstrings, and robust logging and error handling.

Usage (example):
 python pipeline.py \
   --fastq1 /path/to/R1.fastq.gz \
   --fastq2 /path/to/R2.fastq.gz \
   --ref /path/to/GRCh38.fasta \
   --outdir /local/output/dir \
   --threads 4

Make sure FastQC, bwa, samtools, bcftools are installed and on PATH.

"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


# -------------------------
# Logging and Exceptions
# -------------------------

logger = logging.getLogger("fastq2vcf")
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler(sys.stdout)
handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)


class PipelineError(Exception):
    """Generic pipeline error."""


# -------------------------
# Utility functions
# -------------------------


def check_executable(name: str) -> bool:
    """Return True if `name` is found on PATH.

    Prefer not to invoke the executable just to check version unless needed.
    """
    path = shutil.which(name)
    logger.debug("Checking executable %s: %s", name, path)
    return path is not None


def validate_file(path: Path, must_exist: bool = True) -> None:
    """Raise PipelineError if the path is invalid (or missing when must_exist=True)."""
    if must_exist and not path.exists():
        raise PipelineError(f"Required file not found: {path}")


def run_command(cmd: List[str], capture_output: bool = True, cwd: Optional[Path] = None) -> Tuple[str, str]:
    """Run command safely without shell, return (stdout, stderr) or raise PipelineError on non-zero exit.

    We avoid printing file contents. We log command invocation and errors only.
    """
    logger.info("Running: %s", " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE if capture_output else None,
            stderr=subprocess.PIPE if capture_output else None,
            cwd=str(cwd) if cwd else None,
            check=True,
            text=True,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        logger.debug("Command finished: %s (stdout bytes=%d, stderr bytes=%d)", cmd[0], len(stdout), len(stderr))
        return stdout, stderr
    except subprocess.CalledProcessError as e:
        out = e.stdout or ""
        err = e.stderr or ""
        logger.error("Command failed (%s): exit=%s stdout_len=%d stderr_len=%d", cmd[0], e.returncode, len(out), len(err))
        # Log limited amount of stderr for debugging without dumping files
        truncated_err = (err[:1000] + "...(truncated)") if len(err) > 1000 else err
        logger.error("stderr (truncated): %s", truncated_err)
        raise PipelineError(f"Command '{' '.join(cmd)}' failed with exit code {e.returncode}") from e


# -------------------------
# Pipeline steps
# -------------------------


def fastqc(fastq_paths: List[Path], out_dir: Path) -> None:
    """Run FastQC on provided FASTQ files.

    Args:
      fastq_paths: list of FASTQ Path objects (can be gzipped)
      out_dir: directory where FastQC reports will be written

    Raises PipelineError on failure.
    """
    logger.info("Starting FastQC for %d files", len(fastq_paths))
    validate_file(out_dir, must_exist=False)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not check_executable("fastqc"):
        raise PipelineError("fastqc executable not found on PATH")

    cmd = ["fastqc", "-o", str(out_dir), "-t", "1"] + [str(p) for p in fastq_paths]
    run_command(cmd)
    logger.info("FastQC finished, reports at %s", out_dir)


def ensure_bwa_index(reference_fasta: Path) -> None:
    """Ensure BWA index files exist; if not, create them with `bwa index`.

    BWA index files are: .amb, .ann, .bwt, .pac, .sa
    """
    validate_file(reference_fasta)
    required_suffixes = [".amb", ".ann", ".bwt", ".pac", ".sa"]
    missing = [s for s in required_suffixes if not (reference_fasta.with_suffix(reference_fasta.suffix + s)).exists()]
    # The above with_suffix approach is not ideal for multi-suffix names; instead check straightforwardly
    # We'll test presence by appending suffixes to the full filename
    base = str(reference_fasta)
    missing = [s for s in required_suffixes if not Path(base + s).exists()]

    if not missing:
        logger.debug("BWA index files already present for %s", reference_fasta)
        return

    if not check_executable("bwa"):
        raise PipelineError("bwa executable not found on PATH; cannot create index")

    logger.info("BWA index files missing: %s. Creating with 'bwa index'...", missing)
    run_command(["bwa", "index", base])
    logger.info("bwa index completed for %s", reference_fasta)


def ensure_fasta_fai(reference_fasta: Path) -> None:
    """Ensure samtools FASTA index (.fai) exists for reference; create with samtools faidx if missing."""
    validate_file(reference_fasta)
    fai = reference_fasta.with_suffix(reference_fasta.suffix + ".fai")
    if fai.exists():
        logger.debug("FASTA .fai index present: %s", fai)
        return
    if not check_executable("samtools"):
        raise PipelineError("samtools not found on PATH; cannot create .fai")
    logger.info("Creating FASTA index (.fai) with samtools faidx for %s", reference_fasta)
    run_command(["samtools", "faidx", str(reference_fasta)])


def bwa_mem_align(fastq1: Path, fastq2: Optional[Path], reference_fasta: Path, out_sam: Path, threads: int = 4) -> None:
    """Run `bwa mem` to align FASTQ(s) to reference and write SAM to out_sam.

    Supports paired-end (fastq2 provided) or single-end (fastq2 is None).
    """
    validate_file(fastq1)
    if fastq2:
        validate_file(fastq2)
    validate_file(reference_fasta)
    out_sam.parent.mkdir(parents=True, exist_ok=True)

    if not check_executable("bwa"):
        raise PipelineError("bwa executable not found on PATH")

    ensure_bwa_index(reference_fasta)

    cmd = ["bwa", "mem", "-t", str(threads), str(reference_fasta), str(fastq1)]
    if fastq2:
        cmd.append(str(fastq2))

    # Write SAM to file via stdout redirection in Python
    logger.info("Running bwa mem -> %s", out_sam)
    try:
        with open(out_sam, "w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE, text=True, check=True)
            stderr = proc.stderr or ""
            if stderr:
                logger.debug("bwa mem stderr (len=%d)", len(stderr))
    except subprocess.CalledProcessError as e:
        logger.error("bwa mem failed: %s", e.stderr if e.stderr else "(no stderr)")
        raise PipelineError("bwa mem failed") from e

    logger.info("bwa mem completed, SAM at %s", out_sam)


def sam_to_sorted_bam(sam: Path, sorted_bam: Path, threads: int = 4) -> None:
    """Convert SAM to BAM, sort, and index using samtools.

    Produces sorted BAM and sorted BAM index (.bai).
    """
    validate_file(sam)
    sorted_bam.parent.mkdir(parents=True, exist_ok=True)

    if not check_executable("samtools"):
        raise PipelineError("samtools executable not found on PATH")

    # Convert SAM -> BAM (unsorted), then sort -> sorted_bam
    unsorted_bam = sorted_bam.with_suffix(".unsorted.bam")
    try:
        logger.info("Converting SAM to BAM: %s -> %s", sam, unsorted_bam)
        run_command(["samtools", "view", "-bS", "-o", str(unsorted_bam), str(sam)])

        logger.info("Sorting BAM -> %s", sorted_bam)
        run_command(["samtools", "sort", "-@", str(threads), "-o", str(sorted_bam), str(unsorted_bam)])

        logger.info("Indexing sorted BAM -> %s.bai", sorted_bam)
        run_command(["samtools", "index", str(sorted_bam)])

    finally:
        # Remove unsorted intermediate if it exists
        if unsorted_bam.exists():
            try:
                unsorted_bam.unlink()
                logger.debug("Removed intermediate %s", unsorted_bam)
            except Exception:
                logger.debug("Could not remove %s", unsorted_bam)

    logger.info("BAM sorted and indexed: %s", sorted_bam)


def call_variants_bcftools(sorted_bam: Path, reference_fasta: Path, out_vcf_gz: Path, threads: int = 4) -> None:
    """Call variants using bcftools: mpileup | call -> compressed VCF (.vcf.gz).

    Produces compressed VCF and index (.tbi).
    """
    validate_file(sorted_bam)
    validate_file(reference_fasta)
    out_vcf_gz.parent.mkdir(parents=True, exist_ok=True)

    if not check_executable("bcftools"):
        raise PipelineError("bcftools not found on PATH")
    if not check_executable("samtools"):
        # bcftools/mpileup rely on samtools indexing and faidx; warn earlier
        raise PipelineError("samtools not found on PATH; required by mpileup")

    ensure_fasta_fai(reference_fasta)

    # We'll run bcftools mpileup and pipe into bcftools call using Popen to avoid shell.
    mpileup_cmd = [
        "bcftools",
        "mpileup",
        "-f",
        str(reference_fasta),
        "-Ou",
        str(sorted_bam),
    ]

    call_cmd = [
        "bcftools",
        "call",
        "-mv",
        "-Oz",
        "-o",
        str(out_vcf_gz),
        "-",
    ]

    logger.info("Running bcftools mpileup | bcftools call -> %s", out_vcf_gz)
    try:
        p1 = subprocess.Popen(mpileup_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=False)
        p2 = subprocess.Popen(call_cmd, stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=False)
        # Close p1 stdout in parent so it receives SIGPIPE if p2 exits
        p1.stdout.close()
        _, err2 = p2.communicate()
        err1 = p1.stderr.read() if p1.stderr else b""

        ret1 = p1.wait()
        ret2 = p2.returncode

        if ret1 != 0 or ret2 != 0:
            # combine stderr for helpful debugging (truncated)
            stderr_combined = (err1 or b"") + (err2 or b"")
            try:
                stderr_text = stderr_combined.decode("utf-8", errors="replace")
            except Exception:
                stderr_text = "<binary stderr>"
            truncated = stderr_text[:2000] + ("...(truncated)" if len(stderr_text) > 2000 else "")
            logger.error("bcftools pipeline failed. stderr (truncated): %s", truncated)
            raise PipelineError("bcftools mpileup/call failed")
    except subprocess.CalledProcessError as e:
        logger.error("bcftools call failed: %s", e)
        raise PipelineError("bcftools call failed") from e

    # Index the VCF
    logger.info("Indexing output VCF: %s", out_vcf_gz)
    run_command(["bcftools", "index", str(out_vcf_gz)])
    logger.info("Variant calling completed: %s", out_vcf_gz)


# -------------------------
# Orchestration
# -------------------------


@dataclass
class PipelineConfig:
    fastq1: Path
    fastq2: Optional[Path]
    reference: Path
    outdir: Path
    threads: int = 4


class FastqToVcfPipeline:
    """High-level orchestration of the pipeline stages.

    This class keeps responsibilities separated into methods for each stage.
    """

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.outdir = cfg.outdir
        self.outdir.mkdir(parents=True, exist_ok=True)

    def prepare(self) -> None:
        """Validate required inputs and tools before running.

        This early validation helps fail fast (and privately) if something is missing.
        """
        logger.info("Preparing pipeline, outputs -> %s", self.outdir)
        validate_file(self.cfg.fastq1)
        if self.cfg.fastq2:
            validate_file(self.cfg.fastq2)
        validate_file(self.cfg.reference)

        # Check required tools
        for t in ("fastqc", "bwa", "samtools", "bcftools"):
            if not check_executable(t):
                raise PipelineError(f"Required tool not found on PATH: {t}")

    def run(self) -> Path:
        """Run the full pipeline end-to-end and return path to final VCF (.vcf.gz).

        Raises PipelineError on failure.
        """
        # 1) FastQC
        qc_dir = self.outdir / "fastqc"
        fastqc([self.cfg.fastq1] + ([self.cfg.fastq2] if self.cfg.fastq2 else []), qc_dir)

        # 2) BWA alignment -> SAM
        sam_out = self.outdir / "alignment" / "aligned.sam"
        bwa_mem_align(self.cfg.fastq1, self.cfg.fastq2, self.cfg.reference, sam_out, threads=self.cfg.threads)

        # 3) SAM -> sorted BAM + index
        sorted_bam = self.outdir / "alignment" / "aligned.sorted.bam"
        sam_to_sorted_bam(sam_out, sorted_bam, threads=self.cfg.threads)

        # Optionally remove SAM to reduce footprint
        try:
            if sam_out.exists():
                sam_out.unlink()
                logger.debug("Removed SAM intermediate: %s", sam_out)
        except Exception:
            logger.debug("Could not remove SAM %s", sam_out)

        # 4) Variant calling -> compressed VCF (.vcf.gz)
        vcf_out = self.outdir / "variants" / "calls.vcf.gz"
        call_variants_bcftools(sorted_bam, self.cfg.reference, vcf_out, threads=self.cfg.threads)

        logger.info("Pipeline completed successfully. Final VCF: %s", vcf_out)
        return vcf_out


# -------------------------
# CLI
# -------------------------


def parse_args(argv: Optional[List[str]] = None) -> PipelineConfig:
    p = argparse.ArgumentParser(description="FASTQ -> VCF privacy-preserving pipeline (single-file)")
    p.add_argument("--fastq1", required=True, help="Path to FASTQ R1 (gz or plain)")
    p.add_argument("--fastq2", required=False, help="Path to FASTQ R2 for paired-end (optional)")
    p.add_argument("--ref", required=True, help="Path to reference FASTA (e.g., GRCh38.fasta)")
    p.add_argument("--outdir", required=True, help="Local output directory for private intermediates and final VCF")
    p.add_argument("--threads", type=int, default=4, help="Threads to use for tools")
    args = p.parse_args(argv)

    cfg = PipelineConfig(
        fastq1=Path(args.fastq1),
        fastq2=Path(args.fastq2) if args.fastq2 else None,
        reference=Path(args.ref),
        outdir=Path(args.outdir),
        threads=args.threads,
    )
    return cfg


def main(argv: Optional[List[str]] = None) -> None:
    try:
        cfg = parse_args(argv)
        pipeline = FastqToVcfPipeline(cfg)
        pipeline.prepare()
        final_vcf = pipeline.run()
        # Final VCF path printed (not contents). Upstream ZKP code may pick this file.
        logger.info("Final compressed VCF available at: %s", final_vcf)
    except PipelineError as e:
        logger.error("Pipeline failed: %s", e)
        sys.exit(2)
    except Exception as e:
        logger.exception("Unexpected error")
        sys.exit(3)


if __name__ == "__main__":
    main()
