from src.pii import redact_pii


def test_redacts_email_and_phone():
    result = redact_pii("Reach me at jane.doe@example.com or 555-123-4567")
    assert "jane.doe@example.com" not in result.redacted_text
    assert "555-123-4567" not in result.redacted_text
    assert "email" in result.found
    assert "phone" in result.found


def test_redacts_card_and_cvv():
    result = redact_pii("My card is 4111 1111 1111 1111, CVV 123")
    assert "4111 1111 1111 1111" not in result.redacted_text
    assert "CVV 123" not in result.redacted_text


def test_redacts_cvv_with_copula_and_preserves_spacing():
    result = redact_pii("My card 4111 1111 1111 1111 was declined, CVV is 123, thanks")
    assert "4111 1111 1111 1111" not in result.redacted_text
    assert "CVV is 123" not in result.redacted_text
    assert "REDACTED]was" not in result.redacted_text
    assert "REDACTED] was" in result.redacted_text


def test_redacts_street_address_with_unit_letter():
    result = redact_pii("I moved to 221B Baker Street, please update my file")
    assert "221B Baker Street" not in result.redacted_text
    assert "street_address" in result.found


def test_hash_mode_is_stable_and_reversible_free():
    a = redact_pii("Email me at jane@example.com", hash_identifiers=True)
    b = redact_pii("Email me at jane@example.com", hash_identifiers=True)
    assert a.redacted_text == b.redacted_text
    assert "jane@example.com" not in a.redacted_text


def test_leaves_clean_text_untouched():
    text = "How do I reset my PIN online?"
    result = redact_pii(text)
    assert result.redacted_text == text
    assert result.found == {}
