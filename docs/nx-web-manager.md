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

Add `127.0.0.1:17780` to BOTH the existing ECS sshd `PermitListen` policy and the NX key's authorized_keys `permitlisten` restrictions, preserving existing 17779. Add `-R 127.0.0.1:17780:127.0.0.1:7780` to the existing NX reverse tunnel and restart that tunnel during an authorized maintenance window. Verify both forwards after reconnect.

In the existing TLS server block, retain its Basic Auth directives and add these locations; if auth is currently configured only inside another location, explicitly apply the same `auth_basic` and `auth_basic_user_file` here:

```nginx
location = /manage { proxy_pass http://127.0.0.1:17780; proxy_set_header Host $host; }
location ^~ /manage/ { proxy_pass http://127.0.0.1:17780; proxy_set_header Host $host; }
```

Keep the existing 17779 command center and Socket.IO proxy unchanged. Check `nginx -t` before an authorized reload. Validate authentication, `/manage` status, and forwarding separately. A startup requires both existing ROS gate nodes to report exact false; no gate state is changed. This service has no stop or motion endpoint.


Optional: to make the existing `/command-center` entry lead to the manager when the app is unavailable, add this exact-match location to the same authenticated TLS server. Keep the existing general proxy and Socket.IO locations unchanged. Apply the same Basic Auth directives here if they are not inherited from the server block.

```nginx
location = /command-center {
    proxy_pass http://127.0.0.1:17779;
    proxy_set_header Host $host;
    proxy_intercept_errors on;
    error_page 502 504 =302 /manage/;
}
```
