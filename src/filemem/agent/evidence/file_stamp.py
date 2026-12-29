"""Cheap file identity used to notice a changed source."""

import os


def stamp(path):
    try:
        st = os.stat(path, follow_symlinks=False)
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
    except OSError:
        return None
