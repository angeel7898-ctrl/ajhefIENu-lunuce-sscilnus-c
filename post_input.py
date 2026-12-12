"""Normalize decorated Telegram game posts without inferring missing facts."""
import re

_FLAGS = re.compile(r'[\U0001F1E6-\U0001F1FF]{2}')
_AD = re.compile(r'(?:купить\s+(?:приват|премиум)|премиум\s+игры|тех\s*поддерж|установить\s+файл|больше\s+реакци|больше\s+игр|подпис(?:аться|ывай)|личная\s+оценка|оценка\s+(?:игры|админа)|комментарий)', re.I)
_LABELS = {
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
_PLATFORM = re.compile(r'(?<!\w)(?:android|андроид|windows|виндовс|linux|линукс|macos|ios|мобильная)(?!\w)', re.I)
_SHOTS = re.compile(r'(?:скрин(?:шот)?[а-я]*|screenshots?)', re.I)


def clean_edge(text):
    text = _FLAGS.sub('', text).replace('\ufe0f', '').replace('\u200b', '')
    return re.sub(r'^[^\w#(\[]+|[^\w).!?\]/:+-]+$', '', text.strip(), flags=re.UNICODE).strip()


def link_kind(label):
    if _SHOTS.search(label or ''):
        return 'screenshots'
    if _AD.search(label or '') or re.search(r'скачать|download|приват|поддержк', label or '', re.I):
        return 'ignore'
    return 'source'


def normalize_post(text):
    """Return canonical lines, retaining explicit values and skipping ad blocks."""
    out = []
    current = None
    title_seen = False
    has_metadata = False
    for raw in (text or '').splitlines():
        line = clean_edge(raw)
        if not line or not re.search(r'[\w#]', line):
            continue
        # Alternate colon glyphs and ornamental letters in headings.
        line = line.replace('：', ':').replace('﹕', ':')
        pair = re.match(r'^([^:]{1,60}):\s*(.*)$', line)
        label = None
        value = ''
        if pair:
            key = re.sub(r'[^\w]', '', pair.group(1)).casefold()
            label = _LABELS.get(key)
            value = clean_edge(pair.group(2))
        if label is None:
            key = re.sub(r'[^\w]', '', line).casefold()
            if key in ('описание', 'информация'):
                if key == 'информация':
                    current = None
                    continue
                label, value = 'Описание', ''
            elif _SHOTS.search(line) and len(line) < 250:
                urls = re.findall(r'https?://\S+', line)
                if urls:
                    label, value = 'Скриншоты', urls[0]
                else:
                    label, value = 'Скриншоты', ''
        if label:
            if label == 'Платформа' and '#' in value and not _PLATFORM.search(value):
                # Some channels incorrectly call the tag block "Platform".
                label = 'Теги'
            if label == 'Язык':
                value = re.sub(r'#', ' ', _FLAGS.sub('', value))
                value = ', '.join(re.split(r'\s*[,;/+]\s*|\s+', value.strip()))
            if label in ('Платформа', 'Жанр', 'Статус'):
                value = value.replace('#', '').strip()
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
        if current == 'Описание':
            out.append(line)
        elif current == 'Теги' and line.startswith('#'):
            out[-1] += ' ' + line
        elif current == 'Название' and not has_metadata:
            out[-1] += ' ' + line
        elif not title_seen and not re.match(r'https?://|#', line):
            out.append(line)
            current = 'free_title'
            title_seen = True
        elif current == 'free_title' and not has_metadata and not line.startswith('#'):
            out[-1] += ' ' + line
        elif has_metadata and len(line) >= 70 and not line.startswith('#'):
            out.append('Описание: ' + line)
            current = 'Описание'
        else:
            out.append(line)
            current = None
    return '\n'.join(out)
