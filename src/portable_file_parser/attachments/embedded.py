"""Parse Office images with the same shared budget used for nested email files."""
import dataclasses
import hashlib
import tempfile
from pathlib import Path
from urllib.parse import quote

from portable_file_parser.models import ParseResult
from portable_file_parser.utils import safe_name, relative_path


def image_handler(options, budget, depth, source):
    def parse(payload, filename, placement):
        from portable_file_parser.core import parse_file
        uri = f"attachment://{quote(source, safe='')}/{budget['count']}/{quote(filename, safe='')}"
        limits = options.limits
        skipped = depth >= limits.max_attachment_depth or len(payload) > limits.max_attachment_bytes or budget['count'] >= limits.max_attachments or budget['bytes'] + len(payload) > limits.max_total_attachment_bytes
        if skipped:
            child = ParseResult(name=filename, path=uri, type=Path(filename).suffix.lstrip('.'), modality="image", size=len(payload), creation_date=None, modification_date=None).to_dict()
            child['warnings'].append("Embedded image exceeds shared attachment limits; parsing skipped.")
        else:
            budget['count'] += 1
            budget['bytes'] += len(payload)
            from portable_file_parser.attachments.cache import store_attachment
            cache = store_attachment(payload, options.attachment_cache_dir)
            child_options = dataclasses.replace(options, creation_date=None, modification_date=None, latitude=None, longtitude=None, location=None, location_metadata_files=(), derive_dir=None)
            with tempfile.TemporaryDirectory(prefix="portable-office-image-") as directory:
                temporary = Path(directory) / safe_name(filename)
                temporary.write_bytes(payload)
                child = parse_file(temporary, child_options, _depth=depth + 1, _budget=budget, _source=uri)
            child.update(name=filename, path=uri, creation_date=None, modification_date=None)
            child['warnings'] = [item for item in child['warnings'] if not item.startswith('Creation time is unavailable')]
        child['attachment'] = {**placement, 'sha256': hashlib.sha256(payload).hexdigest()}
        if not skipped:
            child['attachment'].update(cache)
        if not skipped and options.extract_attachments and options.derive_dir is not None:
            output = options.derive_dir / f"image-{budget['count']}-{safe_name(filename)}"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(payload)
            child['artifacts'].append({'kind': 'embedded_image', 'path': relative_path(output)})
        return child
    parse.can_extract = lambda: depth < options.limits.max_attachment_depth and budget['count'] < options.limits.max_attachments and budget['bytes'] < options.limits.max_total_attachment_bytes
    return parse
