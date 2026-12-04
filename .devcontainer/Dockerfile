FROM mcr.microsoft.com/devcontainers/python:1-3.11-bookworm
# Buang repositori apt Yarn bawaan image yang kuncinya kedaluwarsa (membuat apt-get update gagal)
RUN rm -f /etc/apt/sources.list.d/yarn.list \
    && (grep -rl "dl.yarnpkg.com" /etc/apt/sources.list.d/ 2>/dev/null | xargs -r rm -f) || true
