"""
音声の読み書き・前処理・音響イベント検出を持つ、Stenciler の音声側の核パッケージ。

`io.py` (`AudioIO`: 復号・リサンプル・FLAC 出力)、`preprocessing.py` (`AudioPreprocessing`: ラウドネスの正規化と無音短縮)、
`loudness.py` (Irodori-TTS から取り込んだ torch 実装のラウドネス測定)、`detection.py` (`AudioEventDetection`: FireRedAED による発話・歌唱・音楽の検出) からなる。
公開 API は `stenciler` パッケージ直下から再エクスポートする。
"""
