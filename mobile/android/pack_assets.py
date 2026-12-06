import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


apk, assets, dex = map(Path, sys.argv[1:])
with ZipFile(apk, "a", compression=ZIP_DEFLATED) as archive:
    archive.write(dex, "classes.dex")
    for file in sorted(assets.rglob("*")):
        if file.is_file():
            archive.write(file, "assets/" + file.relative_to(assets).as_posix())
