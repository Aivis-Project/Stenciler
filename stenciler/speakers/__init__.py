"""
発話区間への話者の割当と、区間内の話者境界の分割を持つ、Stenciler の話者側の核パッケージ。

`assignment.py` (`SpeakerAssignment` / `AnchorPool`: 手動アンカーからの近傍投票と擬似アンカーの反復) と、
`boundaries.py` (`SpeechBoundaries`: 音量の谷を候補にした話者交代の分割) と、
`judgement.py` (`SpeakerRegionJudgement`: 分割・投票の条件・前後の文脈から話者を判定) と、
`voices.py` (`UnknownVoiceDetection`: 話者ダイアライゼーションの塊単位で、アンカーのどの話者でもない声を見つける) からなる。
公開 API は `stenciler` パッケージ直下から再エクスポートする。
"""
