"""The tokens of a submission that works in tokens: which bytes each stands for, kept by the harness.

A submission that declares a vocabulary (harness/api.py) predicts the next token and is given tokens, not bytes. It
says what its tokens are, and may change that as the run goes: learn() returns the changes. The list itself is held
here, by the harness, and the harness finds the token that comes next: that takes looking at bytes not yet scored,
which a submission's code never does. So a submission is only ever handed a token whose prediction is already in.

The tokens 0 to 255 are the single bytes, always: whatever the list, any stream can be told in it. The token that
comes is the longest one the bytes ahead start with (match).

The total of -log2 P(token) is the length of a code for the bytes, as it is with bytes alone: someone holding the
tokens could make the bytes again, and with them every change to the list, since a change is made from tokens that
have passed.
"""
from typing import Any, Optional

BYTES: int = 256                                                           # the tokens that are single bytes
LONGEST: int = 64                                                          # bytes, of one token

Change = tuple[int, Optional[bytes]]                                       # a token, and its bytes; None: no more


class Vocabulary:
    """size: the most tokens there may be (the length of a prediction)."""
    def __init__(self, size: int) -> None:
        if size < BYTES:
            raise ValueError(f'a vocabulary has the {BYTES} bytes at least, not {size} tokens')
        self.size: int = size
        self.pieces: dict[int, bytes] = {b: bytes([b]) for b in range(BYTES)}        # a token's bytes
        self.ids: dict[bytes, int] = {piece: token for token, piece in self.pieces.items()}
        self.longest: int = 1                                              # of the pieces there have been

    def match(self, text: bytes, at: int, end: int) -> tuple[int, int]:
        """The token that text[at:end] starts with, the longest there is, and how many bytes it is."""
        for length in range(min(self.longest, end - at), 1, -1):
            token = self.ids.get(text[at:at + length])
            if token is not None:
                return token, length
        return text[at], 1

    def change(self, changes: Any) -> list[int]:
        """Take the changes a submission's learn() returned, each (token, bytes): the token now stands for those
        bytes, whatever it stood for; or (token, None): it stands for nothing. Returns the tokens changed. A change
        that cannot be made is refused, and the run with it."""
        if changes is None:
            return []
        if not isinstance(changes, (list, tuple)):
            raise ValueError(f'learn must return None or a list of (token, bytes), not {type(changes).__name__}')
        changed: list[int] = []
        for entry in changes:
            if not (isinstance(entry, (list, tuple)) and len(entry) == 2):
                raise ValueError(f'a change to the vocabulary is (token, bytes), not {entry!r}')
            token, piece = entry
            if not isinstance(token, int) or isinstance(token, bool) or not BYTES <= token < self.size:
                raise ValueError(f'a token that can be changed is a whole number from {BYTES} to {self.size - 1}, '
                                 f'not {token!r}')
            if piece is not None:
                if not isinstance(piece, bytes) or not 2 <= len(piece) <= LONGEST:
                    raise ValueError(f'the bytes of token {token} must be 2 to {LONGEST} bytes, not {piece!r}')
                if self.ids.get(piece, token) != token:
                    raise ValueError(f'token {self.ids[piece]} already stands for {piece!r}')
            if token in self.pieces:
                del self.ids[self.pieces.pop(token)]
            if piece is not None:
                self.pieces[token], self.ids[piece] = piece, token
                self.longest = max(self.longest, len(piece))
            changed.append(token)
        return changed

    def state_dict(self) -> dict[str, Any]:
        """As numbers and strings; a byte is the character of the same number."""
        return dict(size=self.size, longest=self.longest,
                    pieces=[[t, p.decode('latin-1')] for t, p in sorted(self.pieces.items()) if t >= BYTES])

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state['size'] != self.size:
            raise ValueError(f"the checkpoint's vocabulary has {state['size']} tokens, this one {self.size}")
        self.pieces = {b: bytes([b]) for b in range(BYTES)}
        self.pieces.update({token: piece.encode('latin-1') for token, piece in state['pieces']})
        self.ids = {piece: token for token, piece in self.pieces.items()}
        self.longest = state['longest']
