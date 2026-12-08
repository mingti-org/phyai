from __future__ import annotations

import pytest

from tools.ci.architecture_contract import source_loading_sites


@pytest.mark.parametrize("source", [
    "import sys\ndef load():\n    sys.path.insert(0, source_dir)\n",
    "import sys as system\ndef load():\n    system.path.append(source_dir)\n",
    "from sys import path as search\ndef load():\n    search.extend([source_dir])\n",
    "import sys\ndef load():\n    sys.path[:] = [source_dir]\n",
    "from importlib.util import spec_from_file_location as load_file\ndef load():\n    load_file('model', source_file)\n",
    "import site\ndef load():\n    site.addsitedir(source_dir)\n",
])
def test_source_loading_detection_is_independent_of_project_and_alias_names(tmp_path, source) -> None:
    path = tmp_path / "runtime.py"
    path.write_text(source)

    assert source_loading_sites(path) == [("load", 3)]


def test_installed_import_and_path_inspection_do_not_load_external_sources(tmp_path) -> None:
    path = tmp_path / "runtime.py"
    path.write_text("import sys\nfrom installed_model import Model\npaths = list(sys.path)\n")

    assert source_loading_sites(path) == []
