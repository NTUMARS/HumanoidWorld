"""Compatibility entry point; implementation lives in whole_body_controller."""

from whole_body_controller.sonic.drive_keyboard import Drive, main

__all__ = ["Drive", "main"]

if __name__ == "__main__":
    main()
