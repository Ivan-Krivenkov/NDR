FROM zeek/zeek:latest

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && zkg autoconfig --force \
    && zkg install --force https://github.com/FoxIO-LLC/ja4-zeek-scripts

COPY local.zeek /usr/local/zeek/share/zeek/site/local.zeek

WORKDIR /logs
