import os.path
import sys
import os
import time

class Logger(object):
    def __init__(self, file_name="Default.txt", stream=sys.stdout):
        self.terminal = stream
        self.log = open(file_name, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass

def logging(log_path):

    if not os.path.exists(log_path):
        os.makedirs(log_path)

    log_file_name = log_path + '/Log-' + time.strftime("%Y%m%d-%H%M%S", time.localtime()) + '.txt'
    sys.stdout = Logger(log_file_name)
    sys.stderr = Logger(log_file_name)


