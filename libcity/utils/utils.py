import importlib
import logging
import datetime
import os
import sys
import numpy as np


def get_executor(config, model):
    try:
        return getattr(importlib.import_module('libcity.executor'),
                       config['executor'])(config, model)
    except AttributeError:
        raise AttributeError('executor is not found')


def get_model(config, data_feature):
    if config['task'] == 'traffic_state_pred':
        try:
            return getattr(importlib.import_module('libcity.model.traffic_flow_prediction'),
                           config['model'])(config, data_feature)
        except AttributeError:
            raise AttributeError('model is not found')
    else:
        raise AttributeError('task is not found')


def get_evaluator(config):
    try:
        return getattr(importlib.import_module('libcity.evaluator'),
                       config['evaluator'])(config)
    except AttributeError:
        raise AttributeError('evaluator is not found')

def get_logger(config, name=None):
    """
    Build logger for PDFormer/LibCity.

    This version does two things:
    1. logger.info(...) will be written into the .log file.
    2. print(...), warnings, model summary and dataset loading outputs will also be copied into the same .log file.
    """

    log_dir = './libcity/log'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_filename = '{}-{}-{}-{}.log'.format(
        config['exp_id'],
        config['model'],
        config['dataset'],
        get_local_time()
    )
    logfilepath = os.path.join(log_dir, log_filename)
    abs_logfilepath = os.path.abspath(logfilepath)

    print("FORMAL LOGGER FILE =", abs_logfilepath)
    print("FORMAL LOGGER LOG_LEVEL =", config.get("log_level", "INFO"))

    class TeeStream(object):
        def __init__(self, stream, file_stream):
            self.stream = stream
            self.file_stream = file_stream

        def write(self, data):
            self.stream.write(data)
            self.stream.flush()
            self.file_stream.write(data)
            self.file_stream.flush()

        def flush(self):
            self.stream.flush()
            self.file_stream.flush()

        def isatty(self):
            return False

        def fileno(self):
            return self.stream.fileno()

    logger = logging.getLogger(name)

    logging.disable(logging.NOTSET)

    log_level = str(config.get('log_level', 'INFO')).upper()
    level = getattr(logging, log_level, logging.INFO)

    logger.setLevel(level)
    logger.disabled = False
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass

    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s'
    )

    file_handler = logging.FileHandler(abs_logfilepath, mode='a', encoding='utf-8')
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    # 注意：这里用 sys.__stdout__，避免 logger 的终端输出被 TeeStream 再重复写一遍
    console_handler = logging.StreamHandler(sys.__stdout__)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info('Log directory: %s', log_dir)
    logger.info('Log file: %s', abs_logfilepath)
    logger.info('Log level: %s', log_level)

    for handler in logger.handlers:
        handler.flush()

    # 关键：从这里开始，所有 print / warning / 模型结构输出，也会同步写入 log 文件
    tee_file = open(abs_logfilepath, 'a', encoding='utf-8', buffering=1)
    sys.stdout = TeeStream(sys.__stdout__, tee_file)
    sys.stderr = TeeStream(sys.__stderr__, tee_file)

    print("STDOUT_STDERR_TEE_ENABLED: terminal outputs will also be written into this log file.")

    return logger

def get_local_time():
    cur = datetime.datetime.now()
    cur = cur.strftime('%b-%d-%Y_%H-%M-%S')
    return cur


def ensure_dir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)


def trans_naming_rule(origin, origin_rule, target_rule):
    target = ''
    if origin_rule == 'upper_camel_case' and target_rule == 'under_score_rule':
        for i, c in enumerate(origin):
            if i == 0:
                target = c.lower()
            else:
                target += '_' + c.lower() if c.isupper() else c
        return target
    else:
        raise NotImplementedError(
            'trans naming rule only support from upper_camel_case to '
            'under_score_rule'
        )


def preprocess_data(data, config):
    train_rate = config.get('train_rate', 0.7)
    eval_rate = config.get('eval_rate', 0.1)

    input_window = config.get('input_window', 12)
    output_window = config.get('output_window', 3)

    x, y = [], []
    for i in range(len(data) - input_window - output_window):
        a = data[i: i + input_window + output_window]
        x.append(a[0: input_window])
        y.append(a[input_window: input_window + output_window])
    x = np.array(x)
    y = np.array(y)

    train_size = int(x.shape[0] * (train_rate + eval_rate))
    trainx = x[:train_size]
    trainy = y[:train_size]
    testx = x[train_size:x.shape[0]]
    testy = y[train_size:x.shape[0]]
    return trainx, trainy, testx, testy
