# NX web manager deployment (apply only after review)

The manager runs on NX loopback port 7780 and needs the same checkout and `.venv` as DimOS. Set the exact public HTTPS origin, without a path, in the unit below. The page and POST endpoints must remain behind the existing ECS Basic Auth. Do not expose NX 7780 directly.

`~/.config/systemd/user/dimos-nx-manager.service` (replace checkout and origin):

```ini
[Unit]
Description=NX local web manager
After=network.target
[Service]
WorkingDirectory=/path/to/dimos-nx-onboard
Environment=DIMOS_NX_PUBLIC_ORIGIN=https://your-public-host
ExecStart=/path/to/dimos-nx-onboard/.venv/bin/python -m scripts.nx_web_manager
Restart=on-failure
[Install]
WantedBy=default.target
```

Enable linger for the NX user, then `systemctl --user daemon-reload` and `systemctl --user enable --now dimos-nx-manager.service`. Launches use a named transient user service, and the two startup scripts use separate transient user scopes. Restarting the manager does not terminate the worker or launched processes. Inspect failures with `journalctl --user -u dimos-nx-web-launch.service`.

Add `127.0.0.1:17780` to both the existing ECS sshd `PermitListen` policy and the NX key's `authorized_keys` restrictions, preserving the existing 17779 permission. Use a separate enabled NX user service for the management tunnel. Reuse the console tunnel's SSH config with `-R 127.0.0.1:17780:127.0.0.1:7780` and `Restart=always`. Verify both loopback forwards.

Copy the page asset from the checkout to ECS:

```sh
sudo install -D -m 0644 scripts/nx_web_manager.html /var/www/dimos-nx-manager/index.html
```

In the existing authenticated TLS server block, retain its Basic Auth directives. If authentication is configured only inside another location, apply the same `auth_basic` and `auth_basic_user_file` to each location below, including the named location. Serve both page URLs locally and proxy only the API through the existing loopback tunnel:

```nginx
location = /manage {
    root /var/www/dimos-nx-manager;
    try_files /index.html =404;
    add_header Cache-Control "no-store" always;
    add_header X-Frame-Options "DENY" always;
}
location = /manage/ {
    root /var/www/dimos-nx-manager;
    try_files /index.html =404;
    add_header Cache-Control "no-store" always;
    add_header X-Frame-Options "DENY" always;
}
location ~ ^/manage/(status|start|stop)$ {
    proxy_pass http://127.0.0.1:17780;
    proxy_set_header Host $http_host;
    proxy_set_header Authorization "";
    proxy_connect_timeout 3s;
    proxy_read_timeout 20s;
    proxy_intercept_errors on;
    error_page 502 504 = @nx_manager_unavailable;
}
location @nx_manager_unavailable {
    default_type application/json;
    add_header Cache-Control "no-store" always;
    add_header X-Frame-Options "DENY" always;
    return 503 '{"error":"NX unavailable"}';
}
```

Keep the existing 17779 command center and Socket.IO proxy unchanged. Check `nginx -t` before an authorized reload. Validate authentication, `/manage` status, and forwarding separately. Before startup the worker closes the relay and gateway gates in that order and requires both to report exact false. A failure prevents startup; inspect details with `journalctl --user -u dimos-nx-web-launch.service`. The stop endpoint targets the sole NX closed-loop run and does not change gates or stop the manager, tunnels, or sensor services. Inspect stop failures with `journalctl --user -u dimos-nx-web-stop.service`.


To send visitors to the manager when DimOS is stopped, copy the existing Command Center proxy settings into an exact `/command-center` location in the same authenticated TLS server. Set its upstream error handler as shown below. Keep the general proxy and Socket.IO locations unchanged.

```nginx
location = /command-center {
    proxy_pass http://127.0.0.1:17779;
    proxy_set_header Host $http_host;
    proxy_set_header Authorization "";
    proxy_intercept_errors on;
    error_page 502 504 = @nx_manage;
}

location @nx_manage {
    return 302 /manage/;
}
```
