## Конфигурация Zeek для исследовательского стенда NDR (Задача 2.2)

@load base/protocols/conn
@load base/protocols/dns
@load base/protocols/ssl
@load base/protocols/http
@load base/files/x509

# Игнорировать ошибки контрольных сумм при анализе локальных дампов Wireshark
redef ignore_checksums = T;

# Загрузка всех установленных через zkg пакетов (включая FoxIO-LLC/ja4)
@load packages
