import os
import tempfile
from pathlib import Path

scratch = Path(__file__).resolve().parents[1] / '.test-tmp'
scratch.mkdir(exist_ok=True)
tempfile.tempdir = str(scratch)
os.environ['TMP'] = str(scratch)
os.environ['TEMP'] = str(scratch)
