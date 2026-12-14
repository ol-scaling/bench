"""A submission's tokens, kept by the harness: the longest match, and only the changes that can be made."""
import pytest
from harness.vocabulary import LONGEST, Vocabulary


def test_at_first_every_byte_is_its_own_token():
    table = Vocabulary(300)
    assert [table.match(b'abc', at, 3) for at in range(3)] == [(97, 1), (98, 1), (99, 1)]


def test_the_longest_token_that_fits_is_the_one_that_comes():
    table = Vocabulary(300)
    assert table.change([(256, b'ab'), (257, b'abc'), (258, b'bc')]) == [256, 257, 258]
    assert table.match(b'abcd', 0, 4) == (257, 3)
    assert table.match(b'abcd', 0, 2) == (256, 2)                          # no further than it is let look
    assert table.match(b'abcd', 0, 1) == (97, 1)
    assert table.match(b'abcd', 1, 4) == (258, 2) and table.match(b'abcd', 3, 4) == (100, 1)


def test_a_token_can_be_given_other_bytes_or_none():
    table = Vocabulary(300)
    table.change([(256, b'ab')])
    table.change([(256, b'cd')])
    assert table.match(b'ab', 0, 2) == (97, 1) and table.match(b'cd', 0, 2) == (256, 2)
    assert table.change([(256, None)]) == [256] and table.match(b'cd', 0, 2) == (99, 1)
    assert table.change([(256, None)]) == [256]                            # nothing there: nothing to do
    assert table.change(None) == [] and table.change([]) == []


@pytest.mark.parametrize('changes, why', [
    ([(255, b'ab')], 'from 256 to 299'),                                   # a byte's own token
    ([(300, b'ab')], 'from 256 to 299'),                                   # past the size declared
    ([(True, b'ab')], 'from 256 to 299'),
    ([(256, b'a')], 'must be 2 to'),                                       # a single byte has its token
    ([(256, b'a' * (LONGEST + 1))], 'must be 2 to'),
    ([(256, 'ab')], 'must be 2 to'),                                       # text, not bytes
    ([(256, b'ab'), (257, b'ab')], 'token 256 already stands for'),
    ([256], 'is \\(token, bytes\\)'),
    ('ab', 'None or a list'),
    (7, 'None or a list'),
])
def test_a_change_that_cannot_be_made_is_refused(changes: object, why: str):
    with pytest.raises(ValueError, match=why):
        Vocabulary(300).change(changes)


def test_a_vocabulary_has_the_bytes_at_least():
    with pytest.raises(ValueError, match='256 bytes at least'):
        Vocabulary(255)


def test_it_is_saved_and_taken_up_again():
    table, other = Vocabulary(300), Vocabulary(300)
    table.change([(256, b'ab'), (299, bytes([0, 255, 10])), (257, b'xy'), (257, None)])
    other.load_state_dict(table.state_dict())
    assert other.pieces == table.pieces and other.ids == table.ids and other.longest == 3
    with pytest.raises(ValueError, match='300 tokens, this one 400'):
        Vocabulary(400).load_state_dict(table.state_dict())
