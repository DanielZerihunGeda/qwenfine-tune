import re
from pathlib import Path

import yaml


def test_compose_stack_uses_only_exact_version_tags():
    deploy = Path(__file__).parents[1] / "deploy"
    services = yaml.safe_load((deploy / "docker-compose.yml").read_text())["services"]
    assert {"otel-collector", "jaeger", "prometheus", "grafana", "mlflow"} <= services.keys()
    for service in services.values():
        image = service["image"]
        assert re.fullmatch(r"[^:]+:v?\d+\.\d+\.\d+(?:@sha256:[a-f0-9]{64})?", image), image
        for mount in service.get("volumes", []):
            source = mount.split(":")[0]
            if source.startswith("./"):
                assert yaml.safe_load((deploy / source).read_text())
