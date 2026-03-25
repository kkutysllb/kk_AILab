import os
import subprocess
from fastapi import APIRouter, HTTPException
from pathlib import Path

router = APIRouter()

LABS_DIR = Path(__file__).parent.parent.parent.parent / "labs"


@router.get("/list/{module}")
def list_notebooks(module: str):
    module_dir = LABS_DIR / module
    if not module_dir.exists():
        return []
    notebooks = [f.name for f in module_dir.glob("*.ipynb")]
    return notebooks


@router.post("/run/{module}/{notebook}")
def run_notebook(module: str, notebook: str):
    nb_path = LABS_DIR / module / notebook
    if not nb_path.exists():
        raise HTTPException(status_code=404, detail="Notebook not found")
    output_path = nb_path.with_suffix(".output.ipynb")
    result = subprocess.run(
        ["jupyter", "nbconvert", "--to", "notebook", "--execute",
         str(nb_path), "--output", str(output_path)],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise HTTPException(status_code=500, detail=result.stderr)
    return {"status": "done", "output": str(output_path)}
