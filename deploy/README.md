# 部署与容器验收说明（Member C）

## 公开 ACR 镜像地址（可直接提交）

- **最终镜像地址（推荐提交）**：
  `crpi-27a4skg1mcqa8lh1.cn-hangzhou.personal.cr.aliyuncs.com/mds5020-group30/mds5020-api:v1`
- **最新别名**：
  `crpi-27a4skg1mcqa8lh1.cn-hangzhou.personal.cr.aliyuncs.com/mds5020-group30/mds5020-api:latest`
- **镜像 Digest**：`sha256:849cfe5ca0908099898a459840284c01ee413255c5225ff03e47617d8bc772e9`
- **当前状态**：已推送至阿里云 ACR 公开仓库，并在退出登录后完成匿名 `docker pull` 与端到端容器验收。

## 镜像构建命令

在项目根目录执行：

```bash
docker build \
  --build-arg PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple \
  -f deploy/Dockerfile \
  -t mds5020-api:v1 .
```

> 说明：`PIP_INDEX_URL` 默认为 `https://pypi.org/simple`，海外网络环境可省略 `--build-arg`。

## 容器实测验收结果（Linux `x86_64` / Docker 29.6.1）

| 验收项 | 课程要求 | 实测结果 |
| --- | --- | --- |
| 镜像体积 | 解压后 ≤ 4 GB | **310 MB**（`linux/amd64`，已排除训练期 `*.joblib`） |
| 运行内存（`--memory=900m`） | ≤ 900 MB | **85.48 MiB**（占上限 9.50%） |
| 模型预加载 | 启动时加载，禁止懒加载 | `[startup] models loaded in 0.17s`（ACR 拉取回测 0.18s） |
| 离线运行（`--network=none`） | 无 GPU、无外网访问 | 在 `--network=none` 断网容器内运行 `deploy/verify_container.py` 全部通过 |
| 公开匿名拉取验证 | 公开可拉取（Public ACR） | 退出登录并删除本地镜像后，匿名拉取 `:v1`（`amd64/linux`，310 MB）并运行全部接口校验通过（100 次串行 POST：情感 2.26 ms/条、主题 2.31 ms/条） |
| 接口格式与边界输入 | 端口 `5020`，UTF-8 JSON | `/health`、`/predict_sentiment`、`/predict_topic`（正常样例、空串、空格、`null`）全部通过 |
| 串行 HTTP 延迟（200 次） | 越快越好 | 情感分析：**2.07 ms/条**；主题分类：**2.42 ms/条** |

## 验收复跑命令

```bash
# 1. 在 900 MB 内存限制下启动并验收
docker run -d --name mds5020-v1 --memory=900m -p 127.0.0.1:9000:5020 mds5020-api:v1
python3 deploy/verify_container.py --base-url http://127.0.0.1:9000 --bench-n 200
docker stats --no-stream mds5020-v1
docker rm -f mds5020-v1

# 2. 在完全断网模式（--network=none）下验收
docker run -d --name mds5020-v1-offline --memory=900m --network=none mds5020-api:v1
docker exec -i mds5020-v1-offline python - --base-url http://127.0.0.1:5020 --bench-n 20 < deploy/verify_container.py
docker rm -f mds5020-v1-offline
```
