"""Ordered gallery extraction and lossless Firestore packing."""
import ipaddress
import re
from urllib.parse import urljoin, urlsplit
from bs4 import BeautifulSoup


class GalleryImportError(RuntimeError):
    pass


def public_image_url(value, base):
    url = urljoin(base, str(value or '').strip())
    parsed = urlsplit(url)
    host = (parsed.hostname or '').lower()
    if parsed.scheme not in ('http', 'https') or not host or parsed.username or parsed.password:
        return ''
    if host == 'localhost' or host.endswith(('.localhost', '.local')):
        return ''
    try:
        if not ipaddress.ip_address(host).is_global:
            return ''
    except ValueError:
        pass
    return url


def ordered_gallery_urls(raw_html, base_url):
    soup = BeautifulSoup(raw_html or '', 'html.parser')
    root = soup.select_one('article[itemprop="articleBody"], article.tl_article_content, article, main')
    if root is None:
        root = soup.body or soup
    # Keep noscript! Teletype places its ORIGINALS inside noscript/img.
    for node in root.select('header, footer, nav, aside, script, style, form, svg'):
        node.decompose()
    figures = root.select('figure')
    nodes = figures if any(node.find('img') for node in figures) else root.select('img')
    result = []
    for node in nodes:
        img = node if node.name == 'img' else node.find('img')
        if img is None:
            continue
        source = img.get('data-original') or img.get('data-src') or img.get('src') or ''
        srcset = img.get('data-srcset') or img.get('srcset')
        if srcset:
            choices = []
            for part in srcset.split(','):
                pieces = part.strip().split()
                if pieces:
                    try:
                        weight = float(pieces[1][:-1]) if len(pieces) > 1 else 0
                    except ValueError:
                        weight = 0
                    choices.append((weight, pieces[0]))
            if choices:
                source = max(choices, key=lambda x: x[0])[1]
        parent_link = img.find_parent('a', href=True)
        if parent_link and re.search(r'\.(?:jpe?g|png|webp|avif|gif)(?:[?#]|$)', parent_link['href'], re.I):
            source = parent_link['href']
        url = public_image_url(source, base_url)
        if url:
            # Preserve deliberate repetitions and the exact article order.
            result.append(url)
    return result


def image_documents(images, part_size=780000):
    documents = []
    for image_index, image in enumerate(images):
        if len(image) <= part_size:
            documents.append({'data': [image], 'order': len(documents)})
            continue
        pieces = [image[i:i + part_size] for i in range(0, len(image), part_size)]
        for part_index, piece in enumerate(pieces):
            documents.append({'split': True, 'dataPart': piece, 'imageIndex': image_index,
                              'partIndex': part_index, 'partCount': len(pieces),
                              'order': len(documents)})
    return documents
