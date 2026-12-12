"""Stage an uploaded PKA export in a disposable, private directory."""

from pathlib import Path
from re import fullmatch
from shutil import copyfileobj
from stat import S_ISLNK
from tempfile import TemporaryDirectory
from typing import BinaryIO
from zipfile import BadZipFile, ZipFile

from story.db import Database
from story.importer import import_pka_export


MAX_UPLOAD_BYTES = 32 * 1024 * 1024
MAX_EXPANDED_BYTES = 128 * 1024 * 1024
MAX_EXPORT_MEMBERS = 2048
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


class InvalidExportZip(ValueError):
    pass


def _export_members(bundle: ZipFile):
    entries = bundle.infolist()
    if len(entries) > MAX_EXPORT_MEMBERS or sum(entry.file_size for entry in entries) > MAX_EXPANDED_BYTES:
        raise InvalidExportZip("The expanded export exceeds the hosted upload limit.")
    seen = set()
    members = []
    for entry in entries:
        name = entry.filename
        key = name.casefold()
        if key in seen or S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1:
            raise InvalidExportZip("The ZIP contains a duplicate, linked, or encrypted entry.")
        seen.add(key)
        if entry.is_dir() and name == "sessions/":
            continue
        if name != "manifest.json" and not fullmatch(r"sessions/[A-Za-z0-9_][A-Za-z0-9_.-]{0,189}\.jsonl", name):
            raise InvalidExportZip("Zip manifest.json and the sessions directory at the archive root.")
        if name.rsplit("/", 1)[-1].split(".", 1)[0].upper() in _RESERVED:
            raise InvalidExportZip("The export contains an unusable filename.")
        members.append(entry)
    if "manifest.json" not in seen:
        raise InvalidExportZip("The ZIP needs a manifest.json at its root.")
    return members


def import_uploaded_export(database: Database, archive: BinaryIO):
    size = archive.seek(0, 2)
    if size > MAX_UPLOAD_BYTES:
        raise InvalidExportZip("The ZIP exceeds the 32 MiB hosted upload limit.")
    archive.seek(0)
    with TemporaryDirectory(prefix="story-export-") as directory:
        root = Path(directory)
        (root / "sessions").mkdir()
        try:
            with ZipFile(archive) as bundle:
                for entry in _export_members(bundle):
                    with bundle.open(entry) as source, (root / entry.filename).open("xb") as target:
                        copyfileobj(source, target, length=64 * 1024)
        except (BadZipFile, NotImplementedError, RuntimeError) as error:
            raise InvalidExportZip("Story could not read this ZIP export.") from error
        return import_pka_export(database, root)
