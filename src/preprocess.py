"""
Text Preprocessing for Crypto-Sentiment Analysis.

Implements preprocessing pipeline from paper section 4.4:
- URL removal
- @mention masking
- Hashtag/cashtag expansion
- Emoji to text conversion
- Whitespace normalization
"""

import re
from typing import List, Dict

# Crypto/trading emoji mappings
EMOJI_MAP: Dict[str, str] = {
    "🚀": " rocket_up ",
    "🌙": " moon_up ",
    "📈": " chart_up ",
    "📉": " chart_down ",
    "💎": " diamond_hands ",
    "🙌": " hands_up ",
    "🐻": " bear_market ",
    "🐂": " bull_market ",
    "🔥": " fire_hot ",
    "💰": " money_bag ",
    "🤑": " money_face ",
    "😱": " fear_face ",
    "😭": " crying_face ",
    "🎉": " celebration ",
    "⚠️": " warning ",
    "❌": " reject ",
    "✅": " accept ",
    "💀": " dead ",
    "🐋": " whale ",
    "🦈": " shark ",
}

# Compiled regex patterns
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#(\w+)")
CASHTAG_PATTERN = re.compile(r"\$([A-Za-z]{2,5})")
WHITESPACE_PATTERN = re.compile(r"\s+")


def remove_urls(text: str) -> str:
    """Remove HTTP/HTTPS URLs from text."""
    return URL_PATTERN.sub(" ", text)


def mask_mentions(text: str, token: str = "@user") -> str:
    """Replace @mentions with a generic token."""
    return MENTION_PATTERN.sub(token, text)


def expand_hashtags(text: str) -> str:
    """Convert #HODL to HODL."""
    return HASHTAG_PATTERN.sub(r"\1", text)


def expand_cashtags(text: str) -> str:
    """Convert $BTC to BTC."""
    return CASHTAG_PATTERN.sub(r"\1", text)


def convert_emojis(text: str, emoji_map: Dict[str, str] = None) -> str:
    """Convert emojis to text tokens."""
    if emoji_map is None:
        emoji_map = EMOJI_MAP
    for emoji, replacement in emoji_map.items():
        text = text.replace(emoji, replacement)
    return text


def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces and strip."""
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def preprocess(
    text: str,
    mask_mentions_token: str = "@user",
    remove_url: bool = True,
    mask_mention: bool = True,
    expand_tag: bool = True,
    convert_emoji: bool = True,
) -> str:
    """
    Full preprocessing pipeline.
    
    Args:
        text: Input text
        mask_mentions_token: Token to replace @mentions
        remove_url: Whether to remove URLs
        mask_mention: Whether to mask @mentions
        expand_tag: Whether to expand hashtags/cashtags
        convert_emoji: Whether to convert emojis
        
    Returns:
        Preprocessed textget_sinusoidal_encoding
    """
    if remove_url:
        text = remove_urls(text)
    if mask_mention:
        text = mask_mentions(text, mask_mentions_token)
    if expand_tag:
        text = expand_hashtags(text)
        text = expand_cashtags(text)
    if convert_emoji:
        text = convert_emojis(text)
    text = normalize_whitespace(text)
    return text


def preprocess_batch(
    texts: List[str],
    mask_mentions_token: str = "@user",
    **kwargs,
) -> List[str]:
    """Preprocess a batch of texts."""
    return [preprocess(t, mask_mentions_token, **kwargs) for t in texts]
