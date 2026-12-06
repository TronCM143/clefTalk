from gpiozero import Button
from time import sleep
import subprocess

GPIO_PIN = 17
SERVICE = "cleftalk.service"

switch = Button(
	GPIO_PIN,
	pull_up=True,
	bounce_time=0.2
)

previous_state = None
print("Okay ito", flush=True)

while True:
	current_state = switch.is_pressed
	if current_state != previous_state:
		if current_state:
			print("switched on", flush=True)
			action = "start"
		else:
			print("switch off", flush=True)
			action = "stop"
		result = subprocess.run([
			"/usr/bin/systemctl",
			action,
			SERVICE
		])
		if result.returncode == 0:
			previous_state = current_state
		else:
			print("service command failed", flush=True)
			sleep(3)
	sleep(0.2)

