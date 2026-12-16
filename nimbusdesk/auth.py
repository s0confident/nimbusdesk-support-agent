import hashlib
import hmac
import json
import re
from dataclasses import dataclass, replace

from fastapi import HTTPException, Request

from nimbusdesk.config import Settings


@dataclass(frozen=True)
class Identity:
    user_id: str
    tenant_id: str
    role: str
    namespace: str = "default"

    @property
    def pseudonym(self) -> str:
        return hashlib.sha256(f"{self.namespace}:{self.user_id}".encode()).hexdigest()[:16]


class Auth:
    def __init__(self, settings: Settings) -> None:
        self.identities = json.loads(settings.auth_tokens)
        self.experiment_token = settings.experiment_token
        if not self.identities:
            raise ValueError("Нужны непрозрачные токены тестовых пользователей")
        for token, identity in self.identities.items():
            if len(token) < 24 or identity["role"] not in ("user", "operator"):
                raise ValueError("Некорректная конфигурация идентичностей")

    def authenticate(self, request: Request) -> Identity:
        header = request.headers.get("authorization", "")
        token = header.removeprefix("Bearer ") if header.startswith("Bearer ") else ""
        record = next(
            (value for key, value in self.identities.items() if hmac.compare_digest(token, key)), None
        )
        if not record:
            raise HTTPException(401, "Нужен действующий токен")
        identity = Identity(**record)
        namespace = request.headers.get("x-experiment-namespace", "default")
        if namespace != "default":
            self.require_experiment(request)
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", namespace):
                raise HTTPException(400, "Некорректное пространство эксперимента")
            identity = replace(identity, namespace=namespace)
        return identity

    def require_experiment(self, request: Request) -> None:
        supplied = request.headers.get("x-experiment-token", "")
        if not self.experiment_token or not hmac.compare_digest(supplied, self.experiment_token):
            raise HTTPException(403, "Экспериментальный режим выключен или недоступен")
