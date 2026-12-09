"""Question window for the existing retrieval service. No inference rules here."""
import json
import os
from pathlib import Path
import queue
import sqlite3
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / 'data/office/objects.sqlite3'
MODES = {
    'CLIP only â€” fast': 'A',
    'CLIP + Gemma: geometry (detailed only)': 'B',
    'CLIP + Gemma: geometry and texture': 'C',
    'CLIP + Gemma: geometry, texture and relationships': 'D',
    'CLIP + Gemma: all available evidence': 'E',
    'CLIP only - combined 5-view image': 'A_combined',
    'CLIP + Gemma: combined 5-view images': 'B_combined',
}


def collections(database):
    """Inspect an existing database without creating or migrating one."""
    database = Path(database).resolve()
    if not database.is_file():
        raise ValueError('Database not found. Choose an indexed objects.sqlite3 file.')
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as connection:
        rows = connection.execute('SELECT scene_id,COUNT(*) FROM sr_objects GROUP BY scene_id').fetchall()
    return {f'{scene} ({count} objects)': scene for scene, count in rows}


class SearchBackend:
    def __init__(self):
        self.encoder = None
        self.encoder_folder = None

    def search(self, database, scene, question, mode, count, group_appearance=True, progress=None):
        from semantic_retrieval.clip_adapter import ExistingClipEncoder
        from semantic_retrieval.ollama import OllamaJSONClient
        from semantic_retrieval.service import SemanticSearchService
        from semantic_retrieval.store import SemanticStore
        if not question.strip():
            raise ValueError('Type a question first.')
        settings = json.loads((ROOT / 'mapping-settings.json').read_text(encoding='utf-8-sig'))
        folder = Path(settings.get('clip_model_folder', 'model'))
        if not folder.is_absolute():
            folder = ROOT / folder
        if self.encoder is None or self.encoder_folder != folder:
            self.encoder = ExistingClipEncoder(folder)
            self.encoder_folder = folder
        combined = mode.endswith('_combined')
        evidence_mode = mode.split('_')[0]
        client = OllamaJSONClient(settings['model'], timeout=180) if evidence_mode != 'A' else None
        store = SemanticStore(database)
        try:
            if combined:
                from semantic_retrieval.multiview import build_combined_views
                def report(i, n):
                    if progress and (i == 1 or i % 10 == 0 or i == n):
                        progress(f'Preparing combined images {i}/{n}. Existing images are reused.')
                build_combined_views(store, self.encoder, scene, progress=report)
            # Keep each scene's query artifacts under that scene's experiments.
            path = Path(database).resolve()
            scene_root = next((p for p in path.parents if p.name == 'experiments'), path.parent)
            audit = ROOT / 'results'
            service = SemanticSearchService(store, self.encoder, client, audit)
            result = service.search_semantic_objects(question, scene_id=scene,
                top_k=count, evidence_mode=evidence_mode,
                reranking_mode='none' if evidence_mode == 'A' else 'gemma', group_appearance=group_appearance,
                image_representation='combined_5view' if combined else 'individual',
                object_images='combined_5view' if mode == 'B_combined' else 'none',
                enabled_sources=[] if mode == 'B_combined' else None)
            display = {}
            for candidate in result['initial_results']:
                oid = candidate['object_id']
                raw = store.evidence(scene, oid)['raw']
                obj = raw.get('object', {})
                name = obj.get('original_object_name_NOT_FOR_INFERENCE')
                if not name:
                    name = obj.get('raw_unity_item', {}).get('name', oid)
                images = [r[0] for r in store.connection.execute(
                    "SELECT e.image_path FROM sr_embeddings e LEFT JOIN sr_image_representations r USING(embedding_id) WHERE e.scene_id=? AND e.object_id=? AND e.model_id=? AND COALESCE(r.representation,'individual')='individual' ORDER BY e.view_id",
                    (scene, oid, result['retrieval_model']))]
                analysis=raw.get('detailed_geometry_analysis',{})
                labels = [f'View {i+1}' for i in range(len(images))]
                sheet = raw.get('combined_object_image', {})
                if sheet.get('path'):
                    images.insert(0, sheet['path'])
                    labels.insert(0, 'Combined five-view image')
                display[oid] = {'name': name, 'images': images,
                    'image_labels': labels,
                    'geometry_analysis':analysis.get('compact'),
                    'geometry_warnings':analysis.get('warnings',[]),
                    'geometry_analysis_status':analysis.get('status','not indexed')}
            return result, display
        finally:
            store.close()


class SearchWindow:
    def __init__(self, root):
        self.root = root
        self.root.title('Office Object Search')
        self.root.geometry('1120x820')
        self.root.minsize(850, 650)
        self.backend = SearchBackend()
        self.messages = queue.Queue()
        self.result = None
        self.display = {}
        self.photo = None
        self.busy = False
        self.database = tk.StringVar(value=str(DEFAULT_DB))
        self.collection = tk.StringVar()
        self.mode = tk.StringVar(value=next(iter(MODES)))
        self.count = tk.StringVar(value='2')
        self.group_appearance = tk.BooleanVar(value=True)
        self.question = tk.StringVar(value='Find the trash bin')
        self.status = tk.StringVar(value='Ready. Type a question and click Search.')
        self.summary = tk.StringVar(value='Searches stored office objects. This is object retrieval, not a general chatbot.')
        self.reason = tk.StringVar()
        frame = ttk.Frame(root, padding=18)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='Ask about an office object', font=('Segoe UI', 22, 'bold')).pack(anchor='w')
        ttk.Label(frame, text='Example: Find the trash bin, coffee machine, notebook, or green binder.').pack(anchor='w', pady=(3,14))
        settings = ttk.LabelFrame(frame, text='Search collection', padding=10)
        settings.pack(fill='x')
        ttk.Label(settings, text='Database').grid(row=0, column=0, sticky='w')
        self.db_entry = ttk.Entry(settings, textvariable=self.database)
        self.db_entry.grid(row=0, column=1, sticky='ew', padx=8)
        self.browse = ttk.Button(settings, text='Browseâ€¦', command=self.choose_database)
        self.browse.grid(row=0, column=2)
        ttk.Label(settings, text='Collection').grid(row=1, column=0, sticky='w', pady=8)
        self.scene_box = ttk.Combobox(settings, textvariable=self.collection, state='readonly')
        self.scene_box.grid(row=1, column=1, columnspan=2, sticky='ew', padx=8)
        ttk.Label(settings, text='Method').grid(row=2, column=0, sticky='w')
        self.method_box = ttk.Combobox(settings, textvariable=self.mode, values=list(MODES), state='readonly')
        self.method_box.grid(row=2, column=1, sticky='ew', padx=8)
        options = ttk.Frame(settings)
        options.grid(row=2, column=2)
        self.count_label=ttk.Label(options, text='Groups / candidates ')
        self.count_label.pack(side='left')
        self.count_box = ttk.Combobox(options, textvariable=self.count, values=['2','3','5','6','10','20'], state='readonly', width=4)
        self.count_box.pack(side='left')
        settings.columnconfigure(1, weight=1)
        ttk.Label(settings, text='Gemma uses your configured Ollama server. Combined-image methods prepare images on first use.').grid(
            row=3, column=0, columnspan=3, sticky='w', pady=(8,0))
        self.group_box=ttk.Checkbutton(settings,text='Group identical geometry + UV/material/texture before Gemma (count selects groups)',variable=self.group_appearance)
        self.group_box.grid(row=4,column=0,columnspan=3,sticky='w',pady=(6,0))
        question_row = ttk.Frame(frame)
        question_row.pack(fill='x', pady=14)
        self.question_entry = ttk.Entry(question_row, textvariable=self.question, font=('Segoe UI', 13))
        self.question_entry.pack(side='left', fill='x', expand=True)
        self.question_entry.bind('<Return>', lambda event: self.start_search())
        self.search_button = ttk.Button(question_row, text='Search', command=self.start_search)
        self.search_button.pack(side='left', padx=(10,0))
        self.progress = ttk.Progressbar(frame, mode='indeterminate')
        self.progress.pack(fill='x')
        ttk.Label(frame, textvariable=self.status, wraplength=1040).pack(anchor='w', pady=5)
        ttk.Label(frame, textvariable=self.summary, wraplength=1040, font=('Segoe UI', 11, 'bold')).pack(anchor='w', pady=(4,10))
        ttk.Label(frame,textvariable=self.reason,wraplength=1040).pack(anchor='w',pady=(0,8))
        columns = ('clip','gemma','name','score')
        self.table = ttk.Treeview(frame, columns=columns, show='headings', height=5)
        for key, title, width in [('clip','CLIP rank',85),('gemma','Gemma rank',145),('name','Object name (for inspection)',440),('score','CLIP cosine',110)]:
            self.table.heading(key, text=title)
            self.table.column(key, width=width, stretch=key=='name')
        self.table.pack(fill='x')
        self.table.bind('<<TreeviewSelect>>', self.select_object)
        panel = ttk.Panedwindow(frame, orient='horizontal')
        panel.pack(fill='both', expand=True, pady=10)
        left, right = ttk.Frame(panel), ttk.Frame(panel)
        panel.add(left, weight=1)
        panel.add(right, weight=1)
        self.preview = ttk.Label(left, text='Select a result to see its screenshot.', anchor='center')
        self.preview.pack(fill='both', expand=True)
        self.view_number = tk.StringVar()
        self.view_box = ttk.Combobox(left, textvariable=self.view_number, state='readonly')
        self.view_box.pack(fill='x')
        self.view_box.bind('<<ComboboxSelected>>', lambda event: self.show_image())
        self.details = tk.Text(right, wrap='word', height=12, font=('Segoe UI', 10))
        self.details.pack(fill='both', expand=True)
        self.details.configure(state='disabled')
        bottom = ttk.Frame(frame)
        bottom.pack(fill='x')
        self.folder_button = ttk.Button(bottom, text='Open saved result folder', command=self.open_result, state='disabled')
        self.folder_button.pack(side='left')
        ttk.Label(bottom, text='Cosine similarity is not a probability. A possible match is not a verified identity.').pack(side='right')
        self.scene_ids = {}
        self.reload_collections()
        self.root.after(100, self.poll)

    def reload_collections(self):
        try:
            self.scene_ids = collections(self.database.get())
            self.scene_box.configure(values=list(self.scene_ids))
            preferred = next((k for k in self.scene_ids if k.startswith('office_archive_')), next(iter(self.scene_ids), ''))
            self.collection.set(preferred)
            if not preferred:
                raise ValueError('This database has no indexed object collections.')
        except Exception as error:
            self.scene_ids = {}
            self.collection.set('')
            self.status.set(str(error))

    def choose_database(self):
        path = filedialog.askopenfilename(title='Choose retrieval database', filetypes=[('SQLite database','*.sqlite3'),('All files','*.*')])
        if path:
            self.database.set(path)
            self.reload_collections()

    def set_busy(self, busy):
        self.busy = busy
        for widget in (self.search_button, self.browse, self.db_entry, self.question_entry,self.group_box):
            widget.configure(state='disabled' if busy else 'normal')
        for widget in (self.scene_box, self.method_box, self.count_box):
            widget.configure(state='disabled' if busy else 'readonly')
        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()

    def start_search(self):
        if self.busy:
            return
        try:
            database = str(Path(self.database.get()).resolve())
            current = collections(database)
            scene = current.get(self.collection.get())
            if not scene:
                raise ValueError('Choose a collection from the selected database.')
            question = self.question.get().strip()
            if not question:
                raise ValueError('Type a question first.')
            mode = MODES[self.mode.get()]
            count = int(self.count.get())
            grouping = self.group_appearance.get()
        except Exception as error:
            messagebox.showerror('Check search inputs', str(error))
            return
        self.set_busy(True)
        self.result = None
        self.table.delete(*self.table.get_children())
        self.preview.configure(image='', text='Searchingâ€¦')
        self.details.configure(state='normal')
        self.details.delete('1.0','end')
        self.details.configure(state='disabled')
        self.folder_button.configure(state='disabled')
        self.summary.set('')
        self.reason.set('')
        self.status.set('Searching stored CLIP embeddingsâ€¦' if mode=='A' else 'Searching with CLIP and asking Gemma. This may take a few minutes.')
        def work():
            try:
                self.messages.put(('result', self.backend.search(database, scene, question, mode, count,grouping,
                    lambda text: self.messages.put(('progress', text)))))
            except Exception as error:
                self.messages.put(('error', str(error)))
        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        try:
            kind, value = self.messages.get_nowait()
        except queue.Empty:
            pass
        else:
            if kind == 'progress':
                self.status.set(value)
                self.root.after(100, self.poll)
                return
            self.set_busy(False)
            if kind == 'result':
                self.render(*value)
            else:
                self.status.set('Search failed: ' + value)
                self.preview.configure(image='', text='No new result.')
                self.summary.set('The previous answer is not reused as a new answer.')
        self.root.after(100, self.poll)

    def render(self, result, display):
        self.result, self.display = result, display
        self.table.delete(*self.table.get_children())
        ranks = {r['object_id']: r.get('group_rank',r['rank']) for r in result['reranked_results']}
        self.table.heading('gemma',text='Gemma group rank' if result.get('appearance_grouping') else 'Gemma rank')
        self.rows = {}
        for i, row in enumerate(result['initial_results']):
            key = str(i)
            self.rows[key] = row
            self.table.insert('', 'end', iid=key, values=(row['clip_rank'],ranks.get(row['object_id'],'â€”'),
                display[row['object_id']]['name'],f"{row['clip_similarity']:.4f}"))
        initial = result['initial_results']
        first = display[initial[0]['object_id']]['name'] if initial else 'No candidates'
        text = 'CLIP first choice: ' + first + '.'
        stage = result['reranking_stage']
        if stage == 'complete':
            best = result['best_match']
            name = display.get(best.get('object_id'), {}).get('name')
            group=result.get('best_group_match')
            if group and len(group['member_object_ids'])>1:
                text += f" Gemma selected a group of {len(group['member_object_ids'])} matching objects. Unique instance unresolved."
            else:
                text += ' Gemma: ' + (name or 'no selected object') + ' (' + best['status'] + ').'
        elif stage == 'unavailable':
            text += ' Gemma failed or returned invalid output. Only the original CLIP ranking is shown.'
        else:
            text += ' Gemma was not used.' if stage == 'not_requested' else ' No compatible candidates.'
        self.summary.set(text)
        if result.get('selection_reason'):
            self.reason.set("Gemma's stated reason: "+result['selection_reason'])
        elif stage=='complete':
            self.reason.set('No selected match. Select a row to inspect its ranking reason.')
        else:
            self.reason.set('No Gemma reason is available for this run.')
        elapsed = result.get('end_to_end_latency_seconds',0)
        grouping=result.get('appearance_grouping')
        info=f" {grouping['input_candidates']} CLIP candidates â†’ {grouping['comparison_candidates']} comparison groups." if grouping else ''
        error=' '+result['reranking_error'] if result.get('reranking_error') else ''
        self.status.set(f'Finished in {elapsed:.1f} seconds.{info} Results saved automatically.'+error)
        self.folder_button.configure(state='normal')
        if initial:
            self.table.selection_set('0')
            self.table.focus('0')
            self.select_object()
        else:
            self.preview.configure(image='', text='No compatible object screenshots found.')

    def select_object(self, event=None):
        selected = self.table.selection()
        if not selected or not self.result:
            return
        row = self.rows[selected[0]]
        self.selected_id = row['object_id']
        images = self.display[self.selected_id]['images']
        labels = self.display[self.selected_id]['image_labels']
        self.view_box.configure(values=labels)
        self.view_number.set(labels[0] if labels else '')
        self.show_image()
        gemma = next((r for r in self.result['reranked_results'] if r['object_id']==self.selected_id),None)
        ranking_reason=gemma.get('ranking_reason') if gemma else None
        self.reason.set("Gemma's stated reason for this candidate/group: "+ranking_reason if ranking_reason else 'No ranking reason was saved for this object in this run.')
        details = {'object_name_for_inspection':self.display[self.selected_id]['name'],
            'object_id':self.selected_id, 'original_clip_result':row,
            'gemma_result':gemma, 'uncertainties':self.result['uncertainties']}
        details['gemma_reason_for_this_object']=gemma.get('ranking_reason') if gemma else None
        details['gemma_overall_selection_reason']=self.result.get('selection_reason')
        details['reason_note']=self.result.get('reason_note')
        details['geometry_analysis_from_database']={
            'status':self.display[self.selected_id].get('geometry_analysis_status','not indexed'),
            'analysis':self.display[self.selected_id].get('geometry_analysis'),
            'warnings':self.display[self.selected_id].get('geometry_warnings',[])}
        if self.result.get('appearance_grouping'):
            group=next(g for g in self.result['appearance_grouping']['groups'] if any(m['object_id']==self.selected_id for m in g['members']))
            details['appearance_group']={'group_id':group['group_id'],'members':[{'object_id':m['object_id'],'name_for_inspection':self.display[m['object_id']]['name']} for m in group['members']]}
            details['gemma_group_explanation']=next((g for g in self.result.get('reranked_groups',[]) if g['group_id']==group['group_id']),None)
        if self.result.get('reranking_error'):
            details['gemma_error'] = self.result['reranking_error']
        self.details.configure(state='normal')
        self.details.delete('1.0','end')
        self.details.insert('1.0',json.dumps(details,indent=2,ensure_ascii=False))
        self.details.configure(state='disabled')

    def show_image(self):
        try:
            index = self.view_box.current()
            path = self.display[self.selected_id]['images'][index]
            with Image.open(path) as image:
                image = image.convert('RGB')
                image.thumbnail((460,300))
                self.photo = ImageTk.PhotoImage(image)
            self.preview.configure(image=self.photo,text='')
        except (ValueError, KeyError, IndexError, OSError):
            self.photo = None
            self.preview.configure(image='',text='No screenshot available for this object.')

    def open_result(self):
        if self.result:
            os.startfile(self.result['audit_folder'])


def main():
    root = tk.Tk()
    SearchWindow(root)
    root.mainloop()


if __name__ == '__main__':
    main()
