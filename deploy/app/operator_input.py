"""Loopback HTTP transport for the navigation console's operator actions."""
import json
import sys
from urllib.parse import urlsplit


class OperatorError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def parse_operator(data):
    if not isinstance(data, dict) or not isinstance(data.get('session_id'), str):
        raise OperatorError(400, '缺少会话标识')
    action = data.get('action')
    fields = {'session_id', 'action'}
    if action == 'navigate':
        xy = data.get('xy')
        if (not isinstance(xy, list) or len(xy) != 2
                or any(type(v) not in (float, int) or not -sys.float_info.max <= v <= sys.float_info.max for v in xy)):
            raise OperatorError(400, '目标坐标无效')
        fields.add('xy')
        value = ','.join(str(v) for v in xy)
    elif action in ('r', 'stop', 'q'):
        value = None
    else:
        raise OperatorError(400, '未知操作')
    if action in ('navigate', 'r'):
        fields.add('revision')
        if type(data.get('revision')) is not int or data['revision'] < 0:
            raise OperatorError(400, '操作版本无效')
    if set(data) != fields:
        raise OperatorError(400, '操作字段无效')
    return action, value


def handle_operator_post(handler, submit):
    if handler.path != '/api/operator' or submit is None:
        handler.send_error(405)
        return
    try:
        host = handler.headers.get('Host', '')
        origin = handler.headers.get('Origin')
        if (urlsplit('http://' + host).hostname not in ('127.0.0.1', 'localhost', '::1')
                or (origin is not None and origin != 'http://' + host)):
            raise OperatorError(403, '请从本机 SSH 转发的界面操作')
        if handler.headers.get_content_type() != 'application/json':
            raise OperatorError(415, '需要 JSON 操作请求')
        length = int(handler.headers.get('Content-Length', '0'))
        if not 0 < length <= 1024:
            raise OperatorError(400, '操作请求长度无效')
        request = json.loads(handler.rfile.read(length))
        parse_operator(request)
        result = submit(request)
        status = 202
    except OperatorError as error:
        status, result = error.status, {'error': str(error)}
    except (ValueError, UnicodeError):
        status, result = 400, {'error': '操作请求格式无效'}
    body = json.dumps(result, ensure_ascii=False).encode()
    handler.send_response(status)
    handler.send_header('Content-Type', 'application/json; charset=utf-8')
    handler.send_header('Cache-Control', 'no-store')
    handler.send_header('Content-Length', str(len(body)))
    handler.end_headers()
    try:
        handler.wfile.write(body)
    except (BrokenPipeError, ConnectionResetError):
        pass
