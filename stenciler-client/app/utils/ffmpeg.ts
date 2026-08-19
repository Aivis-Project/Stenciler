// 既存の内部参照との互換性だけを保ち、FLAC 書き出しの実体は専用モジュールへ集約する
export { encodeAudioBufferToFLAC } from '~/utils/flac';
