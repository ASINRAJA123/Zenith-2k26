"""Phantom Stock-Out Detector (Zenith'2k26, RT-01).

Finds SKU-store pairs where the system says stock is on hand but sales have gone
silent, and ranks the top 20 shelves each store manager should check every morning.
"""

__version__ = "0.1.0"
