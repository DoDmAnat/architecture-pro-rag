1.  Скрипт [update_index.py](./update_index.py)
2.  cron запуск:
- `crontab -e`
- `0 6 * * * /usr/bin/python3 /path-to/Task6/update_index.py >> /tmp/cron.log 2>&1`
3. Диаграмма: [diagram](./diagram.puml)

Лог
![img.png](img.png)