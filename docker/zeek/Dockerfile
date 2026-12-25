FROM zeek/zeek:latest

# Обновляем git/ca-certificates (нужны zkg для клонирования пакета с GitHub)
# и устанавливаем официальный плагин JA4 от FoxIO-LLC
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && zkg autoconfig --force \
    && zkg install --force https://github.com/FoxIO-LLC/ja4

COPY local.zeek /usr/local/zeek/share/zeek/site/local.zeek

WORKDIR /logs
