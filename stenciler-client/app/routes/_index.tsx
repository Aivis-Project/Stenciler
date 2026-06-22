import { Icon } from '@iconify-icon/react';
import { useEffect } from 'react';

import EditorScreen from '~/components/editor/EditorScreen';
import ExportFilterDialog from '~/components/editor/ExportFilterDialog';
import ReturnStartDialog from '~/components/editor/ReturnStartDialog';
import ShortcutDialog from '~/components/editor/ShortcutDialog';
import SpeakerDefinitionDialog from '~/components/SpeakerDefinitionDialog';
import PreprocessDialog from '~/components/start/PreprocessDialog';
import StartScreen from '~/components/start/StartScreen';
import { SPEAKER_COLOR_PRESETS } from '~/constants';
import { useSnackbar } from '~/contexts/snackbar';
import {
    editingSpeakers,
    isChromiumSupported,
    isEditorReady,
    isSpeakerDialogOpen,
    regions,
    speakers,
} from '~/stores/editor';
import { loadFFmpeg } from '~/utils/ffmpeg';
import { pushHistory } from '~/utils/history';


/**
 * ルートページ。
 * 「Chromium 判定 → スタート / エディタ画面の切替 → 共通ダイアログ群」だけを担う薄いラッパ。
 *
 * 設計意図:
 *  - 編集ロジックや状態は stores/ と utils/ に置き、ここはレイアウト分岐の最小限だけにする。
 *  - スタート・エディタはどちらも自分の状態を持ち、互いに干渉しない (独立した「画面」として動作する)
 */
/** @useSignals */
export default function Index() {
    const { show: showSnackbar } = useSnackbar();

    // ***** Chromium 判定 + FFmpeg 事前ロード *****
    useEffect(() => {
        isChromiumSupported.value = /Chrome|Chromium|Edg\//.test(navigator.userAgent)
            && /Mobile|Android|iPhone|iPad/.test(navigator.userAgent) === false;
        void loadFFmpeg(showSnackbar);
    }, [showSnackbar]);

    // ***** 話者設定ダイアログ「反映」処理 *****
    const applySpeakerEdits = () => {
        pushHistory();
        const nextSpeakers = editingSpeakers.value.map((speaker, order) => ({
            ...speaker,
            order,
            // 空名タグは「タグを追加」を押した後に何も入力しなかった残骸。
            // 名前なしのタグは UI で区別できず、書き出しでも識別できないので反映時に切り落とす
            // (ユーザー意図は「やっぱり追加しない」と解釈)。
            // これにより当該タグを参照するリージョンも下の orphan 検出で tagId が null に降格する
            tags: speaker.tags.filter((tag) => tag.name.trim().length > 0),
        }));
        const nextSpeakerIds = new Set(nextSpeakers.map((speaker) => speaker.id));
        // 話者ごとに有効なタグ ID 集合を作っておき、削除されたタグを参照しているリージョンは tagId を null に戻す
        const validTagIdsBySpeaker = new Map(
            nextSpeakers.map((speaker) => [speaker.id, new Set(speaker.tags.map((tag) => tag.id))]),
        );

        // 削除済み話者のリージョンは画面にも書き出しにも出せなくなるため、適用時に同時に除外する
        regions.value = regions.value
            .filter((region) => nextSpeakerIds.has(region.speakerId))
            .map((region) => {
                if (region.tagId === null) {
                    return region;
                }
                const validTags = validTagIdsBySpeaker.get(region.speakerId);
                // 親話者が削除した (= 当該タグ ID が消えた) ら、リージョンはタグなしへ降格する
                if (validTags === undefined || validTags.has(region.tagId) === false) {
                    return { ...region, tagId: null };
                }
                return region;
            });
        speakers.value = nextSpeakers;
        isSpeakerDialogOpen.value = false;
    };

    return (
        <main className="h-screen overflow-hidden bg-app-normal text-app-normal">
            {/* ***** Chromium 系以外はブロック ***** */}
            {isChromiumSupported.value === false && (
                <div className="fixed inset-0 z-50 flex items-center justify-center bg-app-dark/95 px-6">
                    <div className="max-w-xl rounded-lg border border-app-light bg-app-light p-8 shadow-card">
                        <Icon icon="solar:monitor-bold" width={44} className="text-app-primary" />
                        <h1 className="mt-4 text-2xl font-bold">Chromium 系ブラウザで開いてください</h1>
                        <p className="mt-3 text-sm leading-7 text-app-light">
                            Stenciler は File System Access API と Web Audio API を使うデスクトップ向けツールです。Chrome または Edge で利用してください。
                        </p>
                    </div>
                </div>
            )}

            <div className="h-screen overflow-hidden">
                {isEditorReady.value === true ? <EditorScreen /> : <StartScreen />}
            </div>

            {/* ***** 各種ダイアログ (どの画面でも共通) ***** */}
            <PreprocessDialog />
            <SpeakerDefinitionDialog
                isOpen={isSpeakerDialogOpen.value}
                onOpenChange={(open) => { isSpeakerDialogOpen.value = open; }}
                speakers={editingSpeakers.value}
                colorPresets={SPEAKER_COLOR_PRESETS}
                onSpeakersChange={(nextSpeakers) => { editingSpeakers.value = nextSpeakers; }}
                onApply={applySpeakerEdits}
            />
            <ReturnStartDialog />
            <ShortcutDialog />
            <ExportFilterDialog />
        </main>
    );
}
