"""Fail-closed standalone Tara protocol config; LL128 remains unresolved."""
import pytest
from _example16_support import EXAMPLE, load_module


def test_default_simple_overrides_unsafe_ambient_protocol(monkeypatch):
    monkeypatch.setenv("NCCL_PROTO", "LL128")
    driver = load_module()
    config = driver.validate(driver.load_config(EXAMPLE / "config.yaml"))
    assert config["site"]["nccl_proto"] == "Simple"
    assert driver.environment(config)["NCCL_PROTO"] == "Simple"


@pytest.mark.parametrize("protocol", ["Simple", "LL"])
def test_verified_protocol_is_explicitly_preserved(protocol, monkeypatch):
    monkeypatch.setenv("NCCL_PROTO", "LL128")
    driver = load_module()
    config = driver.load_config(EXAMPLE / "config.yaml")
    config["site"]["nccl_proto"] = protocol
    assert driver.environment(driver.validate(config))["NCCL_PROTO"] == protocol


@pytest.mark.parametrize("protocol", ["LL128", "Simple,LL128", "", "default", "simple", None])
def test_unverified_or_implicit_protocol_fails_closed(protocol):
    driver = load_module()
    config = driver.load_config(EXAMPLE / "config.yaml")
    config["site"]["nccl_proto"] = protocol
    with pytest.raises(ValueError, match="LL128.*Simple/LL"):
        driver.validate(config)


def test_unsafe_protocol_cli_rejected_before_artifact_creation(tmp_path):
    import subprocess
    import sys
    import yaml
    driver = load_module()
    config = driver.load_config(EXAMPLE / "config.yaml")
    config["site"]["nccl_proto"] = "LL128"
    path = tmp_path / "unsafe.yaml"; path.write_text(yaml.safe_dump(config))
    output = tmp_path / "out"
    result = subprocess.run([sys.executable, str(EXAMPLE / "standalone.py"), "--dry-run", "--hosts", "b,a", "--config", str(path), "--out", str(output)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "LL128" in result.stderr
    assert not output.exists()
