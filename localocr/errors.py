"""Exception khusus agar pesan error ke pengguna jelas dan bisa ditangani GUI/CLI."""


class LocalOCRError(Exception):
    """Basis semua error aplikasi."""


class CorruptFileError(LocalOCRError):
    """File gambar/PDF rusak, terenkripsi, atau formatnya tidak didukung."""


class UnsupportedLanguageError(LocalOCRError):
    """Bahasa OCR yang diminta tidak tersedia di folder model."""


class OutOfMemoryOCRError(LocalOCRError):
    """Memori tidak cukup untuk memproses halaman (gambar terlalu besar)."""


class EngineUnavailableError(LocalOCRError):
    """Engine OCR (Tesseract/PaddleOCR) belum terpasang atau model tidak ditemukan."""


class WrongPasswordError(LocalOCRError):
    """Password database salah."""
