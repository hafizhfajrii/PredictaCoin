FROM mcr.microsoft.com/devcontainers/python:1-3.11-bookworm
RUN rm -f /etc/apt/sources.list.d/yarn.list \
    && (grep -rl "dl.yarnpkg.com" /etc/apt/sources.list.d/ 2>/dev/null | xargs -r rm -f) || true
