import hashlib
import hmac
from django.utils import timezone
from rest_framework.authentication import BaseAuthentication, get_authorization_header
from rest_framework.exceptions import AuthenticationFailed
from .models import ModelAPIToken

class ModelAPITokenAuthentication(BaseAuthentication):
    """Bearer token authentication. Each key can access only its bound model."""
    keyword = b"bearer"

    def authenticate(self, request):
        parts = get_authorization_header(request).split()
        if not parts:
            return None
        if parts[0].lower() != self.keyword:
            return None
        if len(parts) != 2:
            raise AuthenticationFailed("Format Authorization harus Bearer <token>.")
        try:
            raw_token = parts[1].decode("utf-8")
        except UnicodeError:
            raise AuthenticationFailed("API token tidak valid.")
        if not raw_token.startswith("kml_") or len(raw_token) < 30:
            raise AuthenticationFailed("API token tidak valid.")
        prefix = raw_token[:16]
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        try:
            token = ModelAPIToken.objects.select_related("created_by", "model_version").get(token_prefix=prefix)
        except ModelAPIToken.DoesNotExist:
            raise AuthenticationFailed("API token tidak dikenal.")
        if not hmac.compare_digest(token.token_hash, token_hash):
            raise AuthenticationFailed("API token tidak valid.")
        if token.revoked_at is not None:
            raise AuthenticationFailed("API token sudah dicabut.")
        if token.expires_at and token.expires_at <= timezone.now():
            raise AuthenticationFailed("API token sudah kedaluwarsa.")
        if token.created_by_id and not token.created_by.is_active:
            raise AuthenticationFailed("Akun pemilik API token tidak aktif.")
        ModelAPIToken.objects.filter(pk=token.pk).update(last_used_at=timezone.now())
        return (token.created_by, token)

    def authenticate_header(self, request):
        return "Bearer"
