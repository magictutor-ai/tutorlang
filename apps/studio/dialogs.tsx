/**
 */

import { type JSX, Text, View } from "nsh";
import { Button, Command, type CommandItem, Dialog, Input } from "nsh/base";
import { StudioIcon, type StudioIconName } from "./icons";
import type { StudioThemePalette } from "./theme";

export interface PaletteActionEntry {
  readonly item: CommandItem;
  readonly icon: StudioIconName;
  readonly detail?: string;
}

export function QuickOpenDialog(props: {
  readonly open: () => boolean;
  readonly query: () => string;
  readonly entries: () => readonly PaletteActionEntry[];
  readonly palette: () => StudioThemePalette;
  readonly onQueryChange: (q: string) => void;
  readonly onClose: () => void;
  readonly onSelectId: (id: string) => void;
}) {
  const entryMap = () => {
    const map = new Map<string, PaletteActionEntry>();
    for (const entry of props.entries()) {
      map.set(entry.item.id, entry);
    }
    return map;
  };

  return (
    <Dialog
      testID="quick-open-dialog"
      open={props.open()}
      animation="fade"
      accessibilityLabel="快速打开课程或运行命令"
      closeOnBackdropPress
      closeOnEscape
      onOpenChange={({ open }) => {
        if (!open) props.onClose();
      }}
      backdropStyle={{
        backgroundColor: "rgba(15, 23, 42, 0.36)",
      }}
      style={{
        marginHorizontal: "auto",
        marginTop: 48,
        width: 560,
        maxWidth: "90%",
        borderRadius: 10,
        borderWidth: 1,
        borderColor: props.palette().border,
        backgroundColor: props.palette().dialogBg,
        overflow: "hidden",
      }}
    >
      <Command
        testID="quick-open-command"
        items={props.entries().map((e) => e.item)}
        query={props.query()}
        onQueryChange={({ query }) => props.onQueryChange(query)}
        placeholder="输入 .tutor 文件名、大纲标题，或 > 搜索命令…"
        autoFocus
        accessibilityLabel="快速打开与命令列表"
        onSelect={({ id }) => {
          props.onClose();
          props.onSelectId(id);
        }}
        onCancel={props.onClose}
        searchPrefix={<StudioIcon name="search" size={14} color={props.palette().textMuted} />}
        searchBarStyle={{
          height: 40,
          flexDirection: "row",
          alignItems: "center",
          gap: 8,
          paddingHorizontal: 12,
          borderBottomWidth: 1,
          borderBottomColor: props.palette().border,
        }}
        searchStyle={{
          flex: 1,
          fontSize: 13,
          color: props.palette().text,
          placeholderColor: props.palette().textFaint,
        }}
        listStyle={{
          maxHeight: 340,
          padding: 6,
          gap: 2,
        }}
        separatorStyle={{
          height: 1,
          backgroundColor: props.palette().border,
          marginVertical: 4,
        }}
        groupStyle={{
          fontSize: 10,
          fontWeight: "700",
          color: props.palette().textFaint,
          paddingHorizontal: 8,
          paddingVertical: 4,
        }}
        itemClass="group rounded-md focus:bg-sky-500/15 hover:bg-slate-500/10"
        itemStyle={{
          paddingHorizontal: 8,
          paddingVertical: 6,
          borderRadius: 6,
        }}
        renderItem={(entry) => {
          const meta = entryMap().get(entry.id);
          return (
            <View
              testID={`cmd-item-${entry.id}`}
              style={{
                flexDirection: "row",
                alignItems: "center",
                gap: 8,
                flex: 1,
              }}
            >
              <StudioIcon
                name={meta?.icon ?? "file-tutor"}
                size={14}
                color={props.palette().accent}
              />
              <Text
                style={{
                  fontSize: 13,
                  fontWeight: "500",
                  color: props.palette().text,
                  numberOfLines: 1,
                }}
              >
                {entry.label}
              </Text>
              {meta?.detail ? (
                <Text
                  style={{
                    flex: 1,
                    fontSize: 11,
                    color: props.palette().textFaint,
                    numberOfLines: 1,
                  }}
                >
                  {meta.detail}
                </Text>
              ) : (
                <View style={{ flex: 1 }} />
              )}
              {entry.shortcutLabel ? (
                <Text
                  style={{
                    fontSize: 11,
                    color: props.palette().textMuted,
                    paddingHorizontal: 5,
                    paddingVertical: 1,
                    borderRadius: 4,
                    borderWidth: 1,
                    borderColor: props.palette().border,
                  }}
                >
                  {entry.shortcutLabel}
                </Text>
              ) : null}
            </View>
          );
        }}
        empty={
          <View style={{ padding: 20, alignItems: "center" }}>
            <Text style={{ fontSize: 12, color: props.palette().textMuted }}>
              未找到匹配的课程或命令
            </Text>
          </View>
        }
      />
    </Dialog>
  );
}

export function EntryNameDialog(props: {
  readonly open: () => boolean;
  readonly title: () => string;
  readonly placeholder: () => string;
  readonly value: () => string;
  readonly error: () => string | null;
  readonly confirmLabel: () => string;
  readonly palette: () => StudioThemePalette;
  readonly onChange: (val: string) => void;
  readonly onCancel: () => void;
  readonly onSubmit: () => void;
}): JSX.Element {
  return (
    <Dialog
      testID="entry-name-dialog"
      open={props.open()}
      animation="fade"
      accessibilityLabel={props.title()}
      closeOnBackdropPress
      closeOnEscape
      onOpenChange={({ open }) => {
        if (!open) props.onCancel();
      }}
      backdropStyle={{
        backgroundColor: "rgba(15, 23, 42, 0.36)",
      }}
      style={{
        marginHorizontal: "auto",
        marginTop: 96,
        width: 400,
        maxWidth: "88%",
        padding: 16,
        gap: 12,
        borderRadius: 10,
        borderWidth: 1,
        borderColor: props.palette().border,
        backgroundColor: props.palette().dialogBg,
      }}
    >
      <View style={{ gap: 10 }}>
        <Text style={{ fontSize: 14, fontWeight: "700", color: props.palette().text }}>
          {props.title()}
        </Text>
        <Input
          testID="entry-name-input"
          value={props.value()}
          placeholder={props.placeholder()}
          autoFocus
          onChange={(e) => props.onChange(e.value)}
          onSubmit={props.onSubmit}
          style={{
            height: 34,
            paddingHorizontal: 10,
            borderRadius: 6,
            borderWidth: 1,
            borderColor: props.palette().border,
            backgroundColor: props.palette().editorBg,
            color: props.palette().text,
            placeholderColor: props.palette().textFaint,
            fontSize: 13,
          }}
        />
        {props.error() ? (
          <Text style={{ fontSize: 11, color: props.palette().errorFg }}>
            {props.error()!}
          </Text>
        ) : null}
        <View style={{ flexDirection: "row", justifyContent: "flex-end", gap: 8 }}>
          <Button
            testID="btn-dialog-cancel"
            onPress={props.onCancel}
            style={{
              paddingHorizontal: 12,
              paddingVertical: 6,
              borderRadius: 6,
              borderWidth: 1,
              borderColor: props.palette().border,
            }}
          >
            <Text style={{ fontSize: 12, color: props.palette().textMuted }}>取消</Text>
          </Button>
          <Button
            testID="btn-dialog-confirm"
            onPress={props.onSubmit}
            style={{
              paddingHorizontal: 12,
              paddingVertical: 6,
              borderRadius: 6,
              backgroundColor: props.palette().accent,
            }}
          >
            <Text style={{ fontSize: 12, fontWeight: "600", color: "#ffffff" }}>
              {props.confirmLabel()}
            </Text>
          </Button>
        </View>
      </View>
    </Dialog>
  );
}
