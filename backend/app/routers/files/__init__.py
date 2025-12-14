from fastapi import APIRouter

from .process_files import process_files

router = APIRouter()

router.post("/process")(process_files)
