"""Normalize decorated Telegram game posts without inferring missing facts."""
import re

_FLAGS = re.compile(r'[\U0001F1E6-\U0001F1FF]{2}')
_AD = re.compile(r'(?:купить\s+(?:приват|премиум)|премиум\s+игры|тех\s*поддерж|установить\s+файл|больше\s+реакци|больше\s+игр|подпис(?:аться|ывай)|личная\s+оценка|оценка\s+(?:игры|админа)|комментарий)', re.I)
_LABELS = {
    'title': 'Название', 'названиеигры': 'Название', 'игра': 'Название',
    'gametitle': 'Название', 'game': 'Название', 'версияигры': 'Версия',
    'build': 'Версия', 'статусигры': 'Статус', 'status': 'Статус',
    'языкигры': 'Язык', 'языкинтерфейса': 'Язык', 'перевод': 'Язык',
    'platforms': 'Платформа', 'системы': 'Платформа', 'genres': 'Жанр',
    'жанригры': 'Жанр', 'краткообигре': 'Описание', 'краткоеописание': 'Описание',
    'описаниеигры': 'Описание', 'аннотация': 'Описание', 'история': 'Описание', 'какиграть': 'Описание', 'завязка': 'Описание',
    'story': 'Описание', 'overview': 'Описание', 'plot': 'Описание',
    'about': 'Описание', 'aboutthegame': 'Описание', 'синопсис': 'Описание',
    'галерея': 'Скриншоты', 'gallery': 'Скриншоты', 'скриншотыигры': 'Скриншоты',
    'геймплей': 'Описание', 'игровойпроцесс': 'Описание', 'сюжет': 'Описание',
    'обигре': 'Описание', 'gameplay': 'Описание', 'сюжетигры': 'Описание',
    'тип': 'Жанр', 'типигры': 'Жанр', 'genre': 'Жанр', 'type': 'Жанр',
    'os': 'Платформа', 'ос': 'Платформа', 'tags': 'Теги',
    'название': 'Название', 'name': 'Название', 'версия': 'Версия', 'version': 'Версия',
    'язык': 'Язык', 'языки': 'Язык', 'languages': 'Язык', 'language': 'Язык',
    'платформа': 'Платформа', 'платформы': 'Платформа', 'platform': 'Платформа',
    'жанр': 'Жанр', 'жанры': 'Жанр', 'теги': 'Теги', 'хэштеги': 'Теги', 'хештеги': 'Теги',
    'статус': 'Статус', 'описание': 'Описание', 'description': 'Описание',
    'реакция': 'Реакция', 'реакцияадмина': 'Реакция',
    'читы': 'Читы', 'читыкигре': 'Читы', 'cheats': 'Читы',
    'оценка': 'Оценка', 'rating': 'Оценка', 'оценкаигры': 'Оценка',
    'оценкаадмина': 'Оценка', 'личнаяоценка': 'Оценка',
    'источник': 'Источник', 'страница': 'Источник', 'страницаигры': 'Источник', 'source': 'Источник',
    'скриншоты': 'Скриншоты', 'скрины': 'Скриншоты', 'screenshots': 'Скриншоты',
    'ссылканаскриншоты': 'Скриншоты', 'ссылканаскрины': 'Скриншоты',
}
_FOOTER = re.compile(r'^(?:скачать(?=\s*[:：]|$)|файл\s+можно\s+скачать|download\s+game|подписаться|наша\s+приватка|буст\s+канала|поддержать\s+канал|скачать\s+игру|наш\s+чат|приватка)\b', re.I)
_IGNORED = {'цензура', 'цензурирование', 'censorship', 'разработчик', 'автор', 'размер', 'датаобновления', 'цена', 'издатель', 'возраст', 'реклама', 'паблик', 'ссылки', 'ссылканаскачивание', 'подписка', 'системныетребования', 'price', 'developer', 'publisher'}
# Match only known headings and explicit separators. Keep punctuation in values.
_NAMES = '|'.join(r'\s*'.join(map(re.escape, key))
                  for key in sorted(set(_LABELS) | _IGNORED, key=len, reverse=True))
_SEP = r'(?:[:：﹕=│┃|•▪▫🔸🔹🤍🖤💜💗💖➤➜→»]|[–—-](?=\s|$))'
_FIELD = re.compile(r'^[^\w#]*(' + _NAMES + r')\s*[]】)*_]*\s*' + _SEP + r'\s*(.*)$', re.I)
_INLINE = re.compile(r'(?:\s+[|│•;]?\s*|[|│;]\s*)(?=[^\w\s#]{0,4}(?:' +
                     _NAMES + r')\s*[:：﹕=🤍])', re.I)


def _field_lines(text):
    pending = None
    for raw in text.splitlines():
        clean = clean_edge(raw)
        if not clean or not re.search(r'[\w#]', clean):
            continue
        match = _FIELD.match(raw.strip())
        # Do not split narrative text such as "Это история: весной ...".
        heading = re.sub(r'[^\w]', '', match[1]).casefold() if match else ''
        if _LABELS.get(heading) == 'Описание':
            parts = re.split(r'\s*[|│]\s*(?=[^\w#]*(?:' + _NAMES + r')\s*[:：=])', raw, flags=re.I)
        else:
            parts = _INLINE.split(raw.strip()) if match or re.search(r'[|│;]', raw) else [raw]
        for part in parts:
            line = clean_edge(part)
            field = _FIELD.match(part.strip())
            key = re.sub(r'[^\w]', '', field[1] if field else line).casefold()
            if key in _LABELS or key in _IGNORED:
                if pending:
                    yield pending + ':'
                pending = None
                value = field[2].strip() if field else ''
                if value or key in _IGNORED or _LABELS.get(key) in ('Описание', 'Скриншоты'):
                    yield key + ': ' + value
                else:
                    pending = key
            elif pending:
                yield pending + ': ' + line
                pending = None
            else:
                yield line
    if pending:
        yield pending + ':'


_PLATFORM = re.compile(r'(?<!\w)(?:android|андроид|win|windows|виндовс|linux|линукс|macos|ios|мобильная)(?!\w)', re.I)
_SHOTS = re.compile(r'(?:скрин(?:шот)?[а-я]*|screenshots?|галерея|gallery)', re.I)


def clean_edge(text):
    text = _FLAGS.sub('', text).replace('\ufe0f', '').replace('\u200b', '')
    return re.sub(r'^[^\w#(\[]+|[^\w).!?\]/:+-]+$', '', text.strip(), flags=re.UNICODE).strip()


def link_kind(label):
    if _SHOTS.search(label or ''):
        return 'screenshots'
    if _FOOTER.match(clean_edge(label or '')) or _AD.search(label or '') or re.search(r'скачать|download|приват|поддержк', label or '', re.I):
        return 'ignore'
    return 'source'


def normalize_post(text):
    """Return canonical lines, retaining explicit values and skipping ad blocks."""
    out = []
    current = None
    title_seen = False
    has_metadata = False
    for raw in _field_lines(text or ''):
        line = clean_edge(raw)
        if not line or not re.search(r'[\w#]', line):
            continue
        # Alternate colon glyphs and ornamental letters in headings.
        line = line.replace('：', ':').replace('﹕', ':')
        if current == 'Скриншоты' and re.match(r'https?://', line):
            out.append('Скриншоты: ' + line)
            continue
        if _FOOTER.match(line):
            current = 'footer'
            continue
        if re.fullmatch(r'(?:#[\w-]+\s*)+', line):
            if current == 'Теги' and out and out[-1].startswith('Теги:'):
                out[-1] += ' ' + line
            else:
                out.append('Теги: ' + line)
            current = 'Теги'
            has_metadata = True
            continue
        pair = re.match(r'^([^:]{1,60}):\s*(.*)$', line)
        label = None
        value = ''
        if pair:
            key = re.sub(r'[^\w]', '', pair.group(1)).casefold()
            if key in _IGNORED:
                current = None
                has_metadata = True
                continue
            label = _LABELS.get(key)
            value = clean_edge(pair.group(2))
        if label is None:
            key = re.sub(r'[^\w]', '', line).casefold()
            if key == 'информация' or _LABELS.get(key) == 'Описание':
                if key == 'информация':
                    current = None
                    continue
                label, value = 'Описание', ''
            elif _SHOTS.match(line) and len(line) < 250:
                urls = re.findall(r'https?://\S+', line)
                if urls:
                    label, value = 'Скриншоты', urls[0]
                else:
                    label, value = 'Скриншоты', ''
        if label:
            if label == 'Жанр' and value.count('#') >= 2:
                label = 'Теги'
            if label == 'Платформа' and '#' in value and not _PLATFORM.search(value):
                # Some channels incorrectly call the tag block "Platform".
                label = 'Теги'
            if label == 'Язык':
                value = re.sub(r'#', ' ', _FLAGS.sub('', value))
                value = ', '.join(re.split(r'\s*[,;/+]\s*|\s+', value.strip()))
            if label in ('Платформа', 'Жанр', 'Статус'):
                value = value.replace('#', '').strip()
            if label == 'Описание' and current == 'Описание':
                if value:
                    out.append(value)
                continue
            if value or label in ('Описание', 'Скриншоты'):
                if label == 'Название':
                    title_seen = True
                out.append(f'{label}: {value}')
            current = label
            has_metadata = has_metadata or label != 'Название'
            continue
        if _AD.search(line) or re.match(r'^(?:информация|закрепл[её]нное|комментарии|купить|премиум|техподдержка)\b', line, re.I):
            # A channel author's rating/comment is not the user's own rating.
            current = None
            continue
        if current == 'footer':
            continue
        if current == 'Описание':
            out.append(line)
        elif current == 'Название' and not title_seen:
            out.append('Название: ' + line)
            title_seen = True
        elif current in ('Название', 'free_title') and len(line) >= 70 and not line.startswith('http'):
            out.append('Описание: ' + line)
            current = 'Описание'
            has_metadata = True
        elif not title_seen and not re.match(r'https?://|#', line):
            out.append(line)
            current = 'free_title'
            title_seen = True
        elif has_metadata and len(line) >= 70 and not line.startswith('#'):
            out.append('Описание: ' + line)
            current = 'Описание'
        else:
            out.append(line)
            current = None
    return '\n'.join(out)
