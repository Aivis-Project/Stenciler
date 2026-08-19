import { REGION_MIN_LENGTH_SEC } from '~/constants';
import {
    activeKeyRegions,
    durationSec,
    orderedSpeakers,
    playheadSec,
    regions,
    selectedRegionIds,
    trackHeight,
} from '~/stores/editor';
import Utils from '~/utils';
import { pushHistory } from '~/utils/history';
import { clearRegionSelection, selectSingleRegion } from '~/utils/selection';
import { snapSecond } from '~/utils/snapping';

import type { ActiveKeyRegion, Region } from '~/types';


/** リージョン ID を生成する (フロント内部用) */
export function createRegionId(): string {
    return `region-${Utils.createUUID()}`;
}


/**
 * 話者タグ ID を生成する。
 * 命名規則は話者の追加分 (`speaker-${UUID}`) と揃え、Region.tagId 経由で rename に耐える設計
 */
export function createTagId(): string {
    return `tag-${Utils.createUUID()}`;
}


/**
 * 指定リージョン群に同じタグを一括付与する。
 * 複数話者にまたがる選択では呼び出し側がメニューを出さない想定
 *
 * @param regionIds 対象リージョン ID 群
 * @param tagId 新しいタグ ID。`null` でタグなし
 */
export function setRegionsTag(regionIds: ReadonlySet<string>, tagId: string | null): void {
    if (regionIds.size === 0) {
        return;
    }
    pushHistory();
    regions.value = regions.value.map((region) => (
        regionIds.has(region.id) === true
            ? { ...region, tagId, origin: 'manual' as const, trust: undefined }
            : region
    ));
}


/**
 * 指定リージョンに紐づくタグを更新する。
 * `null` を渡すとタグを外して通常発話 (タグなし) に戻す
 *
 * @param regionId 対象リージョン ID
 * @param tagId 新しいタグ ID。`null` でタグなし
 */
export function setRegionTag(regionId: string, tagId: string | null): void {
    pushHistory();
    regions.value = regions.value.map((region) => (
        // タグ変更は編集の一種なので、自動検出のまま (未検収) だったリージョンも手動へ昇格させる
        // (手動リージョンには確信度の概念がないため、昇格と同時に古い自動確信度も消す)
        region.id === regionId ? { ...region, tagId, origin: 'manual', trust: undefined } : region
    ));
}


/**
 * リージョンを与えた範囲で新規追加する。
 * 同一話者の既存リージョンと重なる範囲があれば、その重なり部分を新規優先で除外する
 *
 * @param speakerId 追加先の話者 ID
 * @param startSec 開始秒
 * @param endSec 終了秒
 * @param applySnap スナップ吸着を適用するか (Push-to-talk の確定はスナップする)
 */
export function addRegion(speakerId: string, startSec: number, endSec: number, applySnap = true): void {
    const rawStart = Math.min(startSec, endSec);
    const rawEnd = Math.max(startSec, endSec);
    const normalizedStart = Math.min(durationSec.value, Math.max(0, applySnap ? snapSecond(rawStart) : rawStart));
    const normalizedEnd = Math.min(durationSec.value, Math.max(0, applySnap ? snapSecond(rawEnd) : rawEnd));
    if (normalizedEnd - normalizedStart < REGION_MIN_LENGTH_SEC) {
        return;
    }

    pushHistory();
    const region: Region = {
        id: createRegionId(),
        speakerId,
        startSec: Number(normalizedStart.toFixed(3)),
        endSec: Number(normalizedEnd.toFixed(3)),
        tagId: null,
        // ドラッグ・Push-to-talk による直接作成は常に検収済みの手動リージョンとして扱う
        origin: 'manual',
    };
    // 同一話者の重複は不許可なので、新規優先で重なる範囲を持つ既存リージョンを除外する
    regions.value = [
        ...regions.value.filter((item) => (
            item.speakerId !== speakerId
            || item.endSec <= region.startSec
            || item.startSec >= region.endSec
        )),
        region,
    ].sort((a, b) => a.startSec - b.startSec);
    selectSingleRegion(region.id);
}


/**
 * 既存リージョンの両端を新しい値に書き換える。
 * リサイズ / 移動の確定時に呼ぶ。重複排除は呼び出し側でやる
 *
 * @param regionId 対象リージョン ID
 * @param startSec 新しい開始秒
 * @param endSec 新しい終了秒
 * @param withHistory 履歴に積むか (ドラッグ中の中間更新では false にする)
 */
export function updateRegionRange(regionId: string, startSec: number, endSec: number, withHistory = true): void {
    const normalizedStart = Math.min(durationSec.value, Math.max(0, Math.min(startSec, endSec)));
    const normalizedEnd = Math.min(durationSec.value, Math.max(0, Math.max(startSec, endSec)));
    if (normalizedEnd - normalizedStart < REGION_MIN_LENGTH_SEC) {
        return;
    }
    if (withHistory === true) {
        pushHistory();
    }
    regions.value = regions.value.map((region) => (
        region.id === regionId
            ? { ...region, startSec: Number(normalizedStart.toFixed(3)), endSec: Number(normalizedEnd.toFixed(3)) }
            : region
    ));
}


/**
 * 選択中のリージョンをすべて削除する。
 * 何も選択されていなければ何もしない
 */
export function deleteSelectedRegions(): void {
    const ids = selectedRegionIds.value;
    if (ids.size === 0) {
        return;
    }
    pushHistory();
    regions.value = regions.value.filter((region) => ids.has(region.id) === false);
    clearRegionSelection();
}


/** deleteSelectedRegions の別名 (既存 import 互換) */
export function deleteSelectedRegion(): void {
    deleteSelectedRegions();
}


/**
 * 指定リージョン群を一括削除する。
 *
 * @param regionIds 削除対象 ID 群
 */
export function deleteRegions(regionIds: ReadonlySet<string>): void {
    if (regionIds.size === 0) {
        return;
    }
    pushHistory();
    regions.value = regions.value.filter((region) => regionIds.has(region.id) === false);
    const remaining = new Set(selectedRegionIds.value);
    for (const id of regionIds) {
        remaining.delete(id);
    }
    if (remaining.size === 0) {
        clearRegionSelection();
        return;
    }
    selectedRegionIds.value = remaining;
}


/**
 * 指定リージョンを削除する。
 */
export function deleteRegion(regionId: string): void {
    deleteRegions(new Set([regionId]));
}


/**
 * 画面座標の Y 位置から、対応する話者 ID を返す。
 * リージョンを別トラックへドラッグ移動するときに使う
 * @param clientY ポインタの clientY
 * @returns 話者 ID。判定できない場合は null
 */
export function resolveSpeakerIdFromClientY(clientY: number): string | null {
    const container = document.querySelector('[data-track-scroll-container]');
    if (container === null) {
        return null;
    }
    const rect = container.getBoundingClientRect();
    const localY = clientY - rect.top + container.scrollTop;
    const speakers = orderedSpeakers.value;
    if (speakers.length === 0) {
        return null;
    }
    const index = Math.floor(localY / trackHeight.value);
    if (index < 0) {
        return speakers[0].id;
    }
    if (index >= speakers.length) {
        return speakers[speakers.length - 1].id;
    }
    return speakers[index].id;
}


/**
 * リージョン移動・リサイズ確定後に、同一話者内の重複を除去する
 * @param regionId 対象リージョン ID
 */
export function finalizeRegionOverlap(regionId: string): void {
    const region = regions.value.find((item) => item.id === regionId);
    if (region === undefined) {
        return;
    }
    regions.value = regions.value.filter((item) => (
        item.id === regionId
        || item.speakerId !== region.speakerId
        || item.endSec <= region.startSec
        || item.startSec >= region.endSec
    ));
}


/**
 * Push-to-talk: 数字キー押下開始時の処理。
 * 再生中・停止中どちらでも動作する。同一話者の重複は新規優先で除外する
 */
export function beginPushToTalk(key: string): void {
    const index = Number(key) - 1;
    const speaker = orderedSpeakers.value[index];
    if (speaker === undefined) {
        return;
    }
    if (activeKeyRegions.value[key] !== undefined) {
        return;
    }

    pushHistory();
    const regionId = createRegionId();
    const startSec = playheadSec.value;
    // 押し始めた瞬間に再生位置がリージョンの内側にあった場合は、そのリージョンを除去して上書きする
    regions.value = [
        ...regions.value.filter((region) => (
            region.speakerId !== speaker.id
            || !(startSec >= region.startSec && startSec <= region.endSec)
        )),
        // PTT で新規発番するリージョンは常にタグなしから始める (タグ設定は確定後に右クリックで付与)
        // Push-to-talk も人間の直接操作なので、addRegion 同様に手動リージョンとして作る
        { id: regionId, speakerId: speaker.id, startSec, endSec: startSec, tagId: null, origin: 'manual' },
    ];
    activeKeyRegions.value = {
        ...activeKeyRegions.value,
        [key]: { speakerId: speaker.id, regionId, startSec },
    };
    selectedRegionIds.value = new Set([regionId]);
}


/**
 * Push-to-talk: 数字キーを離した時の処理。
 * 確定時にスナップを掛け、同一話者の重複を最終的に除去する
 */
export function endPushToTalk(key: string): void {
    const active = activeKeyRegions.value[key];
    if (active === undefined) {
        return;
    }

    const anchorSec = active.startSec;
    const rawStart = Math.min(anchorSec, playheadSec.value);
    const rawEnd = Math.max(anchorSec, playheadSec.value);
    const finalStartSec = Number(snapSecond(rawStart).toFixed(3));
    const finalEndSec = Number(snapSecond(rawEnd).toFixed(3));
    regions.value = regions.value
        .map((region) => (
            region.id === active.regionId
                ? { ...region, startSec: finalStartSec, endSec: finalEndSec }
                : region
        ))
        .filter((region) => {
            // push-to-talk 確定後に同一話者の重複をまとめて取り除く
            if (region.endSec - region.startSec < REGION_MIN_LENGTH_SEC) {
                return false;
            }
            if (region.id === active.regionId || region.speakerId !== active.speakerId) {
                return true;
            }
            return region.endSec <= finalStartSec || region.startSec >= finalEndSec;
        });

    const nextActive = { ...activeKeyRegions.value };
    delete nextActive[key];
    activeKeyRegions.value = nextActive;
}


/**
 * PTT 中のリージョン範囲を playhead 位置に追従して伸縮する。
 * 押下開始位置 (anchor) より手前へ playhead が戻った場合は、範囲を反転して anchor を終端側に置く
 *
 * @param toSec 現在の playhead 秒
 */
export function extendActivePttRegions(toSec: number): void {
    const active = activeKeyRegions.value;
    if (Object.keys(active).length === 0) {
        return;
    }
    const anchorByRegionId = new Map(
        Object.values(active).map((entry: ActiveKeyRegion) => [entry.regionId, entry.startSec]),
    );
    regions.value = regions.value.map((region) => {
        const anchorSec = anchorByRegionId.get(region.id);
        if (anchorSec === undefined) {
            return region;
        }
        return {
            ...region,
            startSec: Math.min(anchorSec, toSec),
            endSec: Math.max(anchorSec, toSec),
        };
    });
}
