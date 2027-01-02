#
# Licensed to the Apache Software Foundation (ASF) under one or more
# contributor license agreements.  See the NOTICE file distributed with
# this work for additional information regarding copyright ownership.
# The ASF licenses this file to You under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with
# the License.  You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verify testing/conftest.py auto-skips testing/qdp/ but not testing/qdp_python/."""

from types import SimpleNamespace

import pytest

import testing.conftest as conftest_mod


def _fake_item(path: str, keywords: set[str] | None = None):
    markers = []
    return SimpleNamespace(
        fspath=path,
        keywords=keywords or set(),
        markers=markers,
        add_marker=markers.append,
    )


@pytest.mark.parametrize(
    ("path", "should_skip"),
    [
        ("/repo/testing/qdp/test_bindings.py", True),
        ("C:\\repo\\testing\\qdp\\test_bindings.py", True),
        ("/repo/testing/qdp_python/test_device_routing.py", False),
        ("C:\\repo\\testing\\qdp_python\\test_loader_encoding.py", False),
    ],
)
def test_conftest_skips_native_qdp_dir_not_qdp_python(monkeypatch, path, should_skip):
    monkeypatch.setattr(conftest_mod, "_QDP_AVAILABLE", False)
    item = _fake_item(path)
    conftest_mod.pytest_collection_modifyitems(None, [item])
    has_skip = any(m.name == "skip" for m in item.markers)
    assert has_skip is should_skip
