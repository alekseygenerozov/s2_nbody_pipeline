import subprocess

def bash_command(cmd, **kwargs):
	'''Run command from the bash shell'''
	process=subprocess.Popen(['/bin/bash', '-c',cmd],  **kwargs)
	return process.communicate()[0]

def bash_command2(cmd):
	'''Run command from the bash shell and return stdout and stderr output'''
	process=subprocess.Popen(['/bin/bash', '-c',cmd],  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
	return process.communicate()

