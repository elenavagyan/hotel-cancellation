#!/usr/bin/env bash
# Сборка образа и загрузка в Amazon ECR
# Нужны Docker и AWS CLI (aws configure)
#   bash deploy/push_to_ecr.sh eu-central-1
set -euo pipefail
REGION=${1:-eu-central-1}
REPO=hotel-cancellation
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGISTRY="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"

aws ecr describe-repositories --repository-names "$REPO" --region "$REGION" >/dev/null 2>&1 \
  || aws ecr create-repository --repository-name "$REPO" --region "$REGION" >/dev/null
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY"

docker build --platform linux/amd64 -t "$REPO:latest" .
docker tag "$REPO:latest" "$REGISTRY/$REPO:latest"
docker push "$REGISTRY/$REPO:latest"
echo "Образ: $REGISTRY/$REPO:latest"
