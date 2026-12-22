# Деплой на AWS

## 1. Сервер

EC2 → Launch instance:
- Ubuntu 24.04
- t3.small (на t3.micro тоже работает)
- создать key pair, скачать .pem
- в Security group открыть порты 22 и 80

## 2. Копируем проект

```bash
scp -i key.pem -r hotel-cancellation ubuntu@<IP>:~/
```

## 3. Запускаем

```bash
ssh -i key.pem ubuntu@<IP>
cd hotel-cancellation
bash deploy/ec2_setup.sh
```

Скрипт ставит Docker и запускает сайт. Через пару минут сайт будет на `http://<IP>/`.

## Команды

```bash
sudo docker compose ps        # статус
sudo docker compose logs api  # логи
sudo docker compose down      # остановить
```

После защиты не забыть остановить инстанс, иначе AWS продолжит брать деньги.
