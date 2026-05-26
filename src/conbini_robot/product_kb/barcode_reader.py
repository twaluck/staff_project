"""Reads JAN-13 from the Honeywell scanner (primary) or a camera frame via pyzbar (fallback)."""
class BarcodeReader:
    def read_from_scanner(self) -> str | None: raise NotImplementedError
    def read_from_frame(self, frame) -> str | None: raise NotImplementedError
