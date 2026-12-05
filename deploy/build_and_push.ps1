# Build & push (run from project root on a machine with Docker installed)
param(
  [Parameter(Mandatory=$true)][string]$ImageUrl   # e.g. registry.cn-hangzhou.aliyuncs.com/<ns>/<repo>:latest
)

$ErrorActionPreference = "Stop"
docker login $ImageUrl.Split('/')[0]
docker build -f deploy/Dockerfile -t $ImageUrl .
docker push $ImageUrl

# Optional pull-and-test:
# docker pull $ImageUrl
# docker run --rm -p 5020:5020 $ImageUrl
