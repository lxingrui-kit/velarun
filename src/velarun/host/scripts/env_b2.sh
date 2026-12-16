# Map B2/S3 credentials into AWS_* variables for vr-sync
# Usage: source env_b2.sh
set -a
. "${VR_SECRETS:-$HOME/.secrets/.env}"
set +a
export AWS_ACCESS_KEY_ID="${AWS_ACCESS_KEY_ID:-${B2_APPLICATION_KEY_ID:-}}"
export AWS_SECRET_ACCESS_KEY="${AWS_SECRET_ACCESS_KEY:-${B2_APPLICATION_KEY:-}}"
export AWS_ENDPOINT_URL="${AWS_ENDPOINT_URL:-}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-auto}"
export B2_BUCKET="${B2_BUCKET:-}"
